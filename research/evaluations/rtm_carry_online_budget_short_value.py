"""R4833–4836. Reconstruct alternative verification branches on R4540 inputs."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_reply_value as audit
import rtm_carry_online_budget_short_export as archive
import torch

REG = "e7ba37652cae4213cb477d467f9fb2bf76f9f70d"
factor = audit.factor
pred = archive.pred
ROOT = archive.ROOT
LOCK = "2fd3e3840231dfd8d274cf47527d0353368c3fc55bd0830f2431016d2d5fa8c7"
TRIAL = ROOT / "rtm-autoresearch-4540-short-trial.json"


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4833 + i}-short-value.npz"


def capture(i, folder):
    dest = path(i, folder)
    assert not dest.exists()
    d, f, cross, _ = archive.load(i)
    source = pred.inputs.panels.panel(i)
    forecasts = np.concatenate([np.stack([f["one"], f["pairs"][..., 5, :]]), cross])
    states = []
    values = []
    errors = []
    with patch.object(factor.panel.ref, "panel", source):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            s = d["steps"][h]
            flips = d["flips"][h]
            np.testing.assert_array_equal(s, args[3])
            raw = factor.tree(args, slots)
            received = int(bits @ (1 << np.arange(8))) ^ flips
            which = f["first"][:, h]
            answer = (np.tile(flips, 2) >> which.ravel()) & 1
            p = audit.reply_probability(raw, s, received, which, answer)
            branches = []
            for bit in (0, 1):
                replies = np.stack([answer, np.full_like(answer, bit)])
                before, after = factor.posterior(raw, s, received, which, replies)
                branches.append(after)
                if bit == 0:
                    common = before
                else:
                    np.testing.assert_array_equal(common, before)
                for j in (6, 7):
                    other = received ^ (1 << j)
                    stop = int(s[j])
                    alt = factor.posterior(raw, s, other, which, replies)
                    np.testing.assert_array_equal(
                        after[..., :stop, :, :], alt[1, ..., :stop, :, :]
                    )
                    if bit == 0:
                        prob = audit.reply_probability(raw, s, other, which, answer)
                        np.testing.assert_array_equal(p[..., :stop], prob[..., :stop])
                        np.testing.assert_array_equal(
                            common[..., :stop, :, :], alt[0, ..., :stop, :, :]
                        )
            hit = ((flips >> 5) & 1).astype(bool)
            actual = np.where(hit[None, :, None, None, None], branches[1], branches[0])
            posterior = np.stack([common, actual])
            u = int(s[5]) + 2
            reference = forecasts[:, :, h, :, u:]
            pp = p[..., None, None]
            mixture = (1 - pp) * branches[0] + pp * branches[1]
            errs = [
                abs(common - mixture).max(),
                abs(factor.unpack(posterior)[..., u:] - reference).max(),
            ]
            assert max(errs) < 1e-10
            mass = np.take(
                posterior[..., 1:, 0], [u, max(u, int(s[6]))], axis=3
            ).swapaxes(2, 3)
            assert mass.shape == (2, 2, 2, 9, 3)
            q0, q1 = (z[..., 1].sum(-1) for z in branches)
            block = np.stack([p, q0, q1])
            block[..., :u] = 0
            values.append(block)
            states.append(mass)
            errors.append(errs)
            if (h + 1) % 64 == 0:
                print(i, h + 1, flush=True)
    assert len(states) == 256
    pred.model.save(
        dest,
        {
            "registration": np.array(REG),
            "panel": np.array(i),
            "inputs": np.array(pred.sha(pred.inputs.path(i))),
            "scores": np.array(pred.sha(pred.output(i))),
            "crossed": np.array(pred.sha(pred.crossed(i))),
            "values": np.stack(values, axis=2),
            "state": np.stack(states, axis=2),
            "audit": np.array(errors),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panels", type=int, nargs="+", choices=range(4))
    p.add_argument("--folder", type=Path, default=ROOT)
    args = p.parse_args()
    torch.set_num_threads(1)
    for i in args.panels:
        capture(i, args.folder)
