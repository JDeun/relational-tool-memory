"""R4813–4815. Reconstruct both possible replies, without scoring against targets."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_verified_state as state
import torch

factor = state.factor
ROOT = factor.ROOT
REGISTER = "30dd9fae0fa24225255f34991cb2deaf3c76a8bd"


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4813 + i}-reply-value.npz"


def reply_probability(raw, steps, received, first, known):
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    starts = counts.cumsum() - counts
    out = np.zeros((18, 64))
    for size in (64, 128, 256):
        k = np.flatnonzero(counts == size)
        if not k.size:
            continue
        ids = np.arange(size)
        like = raw[0, starts[k] + ids[:, None]]
        like = np.exp(like - like.max(0))
        errors = ids ^ (np.tile(received, 2)[:, None] % size)
        prior = factor.panel.WEIGHTS.reshape(-1, size).sum(0)[errors]
        valid = ((errors >> first.reshape(-1, 1)) & 1) == known[:, None]
        weight = prior * valid
        bit = (errors >> 5) & 1
        zero = (weight * (1 - bit)) @ like
        one = (weight * bit) @ like
        assert zero.min() > 0 and one.min() > 0
        out[:, k] = one / (zero + one)
    return out.reshape(2, 9, 64)


def capture(n, source, lock, predictions, steps, flips, first, one, two, dest):
    i = factor.RUNS.index(n)
    assert not dest.exists() and first.max() < 4 and first.min() >= 0
    official = state.path(i + 5)
    with np.load(official) as z:
        assert str(z["source"]) == state.model.sha(factor.output(i))
        np.testing.assert_array_equal(z["steps"], steps)
        np.testing.assert_array_equal(z["flips"], flips)
        saved = z["state"]
    values = []
    audit = []
    with patch.object(factor.panel.ref, "panel", source):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            s = steps[h]
            np.testing.assert_array_equal(args[3], s)
            u = int(s[5]) + 2
            raw = factor.tree(args, slots)
            received = int(bits @ (1 << np.arange(8))) ^ flips[h]
            which = first[:, h]
            answer = (np.tile(flips[h], 2) >> which.ravel()) & 1
            p = reply_probability(raw, s, received, which, answer)
            branches = []
            for bit in (0, 1):
                replies = np.stack([answer, np.full_like(answer, bit)])
                before, after = factor.posterior(raw, s, received, which, replies)
                branches.append(after)
                if bit == 0:
                    common = before
                else:
                    np.testing.assert_array_equal(common, before)
            hit = ((flips[h] >> 5) & 1).astype(bool)
            actual = np.where(hit[None, :, None, None, None], branches[1], branches[0])
            pp = p[..., None, None]
            mixed = branches[0] * (1 - pp) + branches[1] * pp
            q0, q1 = (x[..., 1].sum(-1) for x in branches)
            new = actual[..., 1].sum(-1)
            old = common[..., 1].sum(-1)
            clocks = [u, max(u, int(s[6]))]
            mass = np.take(
                np.stack([common, actual])[..., 1:, 0], clocks, axis=3
            ).swapaxes(2, 3)
            err = [
                abs(common - mixed).max(),
                abs(mass - saved[:, :, h]).max(),
                abs(new[..., u:] - two[:, h, :, u:]).max(),
                abs(old[..., u:] - one[:, h, :, u:]).max(),
            ]
            v = p * (1 - p) * (q1 - q0) ** 2
            err.append(abs(v - ((1 - p) * (q0 - old) ** 2 + p * (q1 - old) ** 2)).max())
            assert max(err) < 1e-10
            for bit in (6, 7):
                changed = received ^ (1 << bit)
                stop = int(s[bit])
                other = reply_probability(raw, s, changed, which, answer)
                np.testing.assert_array_equal(other[..., :stop], p[..., :stop])
                for j, original in enumerate(branches):
                    replies = np.stack([answer, np.full_like(answer, j)])
                    alt = factor.posterior(raw, s, changed, which, replies)[1]
                    np.testing.assert_array_equal(
                        original[..., :stop, :, :], alt[..., :stop, :, :]
                    )
            block = np.stack([p, q0, q1])
            block[..., :u] = 0
            values.append(block)
            audit.append(err)
            if (h + 1) % 64 == 0:
                print(n, h + 1, flush=True)
    result = np.stack(values, axis=2)
    assert result.shape == (3, 2, 256, 9, 64)
    state.model.save(
        dest,
        {
            "registration": np.array(REGISTER),
            "trial": np.array(n),
            "values": result,
            "audit": np.array(audit),
            "state": np.array(state.model.sha(official)),
            "predictions": np.array(predictions),
            "source": np.array(lock),
        },
    )
    print(dest.name, state.model.sha(dest), flush=True)


def collect(i, folder):
    def wrapped(*args):
        capture(*args[:-1], path(i, folder))

    with TemporaryDirectory() as temp, patch.object(factor, "reconstruct", wrapped):
        factor.collect(i, Path(temp))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", type=int, nargs="+", choices=range(3))
    p.add_argument("--folder", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    for i in args.panels:
        collect(i, args.folder)
