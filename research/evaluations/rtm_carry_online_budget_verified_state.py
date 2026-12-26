"""R4630-4637. Read the verified posterior at arrival and the next eligible read."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_past as past
import torch

factor = past.factor
model = factor.seal.frozen.model
ROOT = factor.ROOT
RUNS = (*past.RUNS, *factor.RUNS)


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4630 + i}-verified-state.npz"


def previous(i):
    return past.output(i) if i < 5 else factor.output(i - 5)


def capture(
    n, source, lock, predictions, steps, flips, first, one, two, dest, *, folder
):
    i = RUNS.index(n)
    target = path(i, folder)
    assert not target.exists()
    prior = previous(i)
    with np.load(prior) as z:
        assert str(z["source"]) == lock and str(z["predictions"]) == predictions
        assert int(z["trial"]) == n
        expected = np.concatenate([np.stack([one, two]), z["cross"]])
    audit = []
    values = []
    start = perf_counter()
    with patch.object(factor.panel.ref, "panel", source):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            s = steps[h]
            np.testing.assert_array_equal(args[3], s)
            raw = factor.tree(args, slots)
            received = int(bits @ (1 << np.arange(8))) ^ flips[h]
            answers = np.stack(
                [(np.tile(flips[h], 2) >> k) & 1 for k in (first[:, h].ravel(), 5)]
            )
            posterior = factor.posterior(raw, s, received, first[:, h], answers)
            u = int(s[5]) + 2
            clocks = [u, max(u, int(s[6]))]
            truth = expected[:, :, h, :, u:]
            error = float(abs(factor.unpack(posterior)[..., u:] - truth).max())
            assert error < 1e-10
            # mass[confirmation set, schedule, path, request, cause]
            mass = posterior[..., 0]
            pair = np.take(mass, clocks, axis=3)
            assert pair.shape == (2, 2, 9, 2, 4)
            assert pair.min() >= 0 and pair.max() <= 1 + 1e-12
            np.testing.assert_allclose(pair.sum(-1), 1, rtol=0, atol=1e-12)
            prefix = 0.0
            count = 0
            for j, k in enumerate(clocks):
                mask = (1 << int((s <= k).sum())) - 1
                a, b = np.where(
                    np.triu((flips[h, :, None] & mask) == (flips[h, None, :] & mask), 1)
                )
                count += len(a)
                if len(a):
                    prefix = max(
                        prefix, float(abs(pair[:, :, a, j] - pair[:, :, b, j]).max())
                    )
            assert prefix < 1e-10
            for bit in (6, 7):
                other = factor.posterior(
                    raw, s, received ^ (1 << bit), first[:, h], answers
                )
                np.testing.assert_array_equal(
                    posterior[..., : s[bit], :, :], other[..., : s[bit], :, :]
                )
            values.append(pair[..., 1:])
            audit.append([error, prefix, count])
            if (h + 1) % 64 == 0:
                print(n, h + 1, perf_counter() - start, flush=True)
    out = np.stack(values, axis=2).swapaxes(3, 4)
    assert out.shape == (2, 2, 256, 2, 9, 3) and sum(row[2] for row in audit) > 0
    same = steps[:, 6] <= steps[:, 5] + 2
    np.testing.assert_array_equal(out[:, :, same, 0], out[:, :, same, 1])
    model.save(
        target,
        {
            "state": out,
            "audit": np.asarray(audit),
            "source": np.array(model.sha(prior)),
            "trial": np.array(n),
            "steps": steps,
            "flips": flips,
        },
    )


def run(i, folder):
    with (
        TemporaryDirectory() as temp,
        patch.object(factor, "reconstruct", partial(capture, folder=folder)),
    ):
        if i < 5:
            past.prepare(i, folder)
        else:
            factor.collect(i - 5, Path(temp))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("panels", type=int, nargs="+", choices=range(8))
    p.add_argument("--folder", type=Path, default=ROOT)
    args = p.parse_args()
    for i in args.panels:
        run(i, args.folder)
