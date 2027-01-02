"""R5478. Fit the decision to use or ignore a reply one panel out at a time."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_replay as replay
import torch

m, score = replay.m, replay.score
REG = "508617e2e3cca2e6dd6ac46b98a81ed06429f215"
DEST = m.ROOT / "rtm-autoresearch-5478-confirmation-attenuation.json"
MODES = ("always", "soft", "hard", "global")
READS = ("internal", "off", "direct2")
PENALTY = 0.05
OLD = (15, 16, 18)


def cells(first, q, lag):
    if first.shape != lag.shape or (lag < 0).any() or q.shape[-1:] != lag.shape:
        raise ValueError("Invalid elapsed time")
    age = (lag >= 3).astype(int) + (lag >= 8)
    return 4 * age + 2 * (abs(q - first) >= 0.01) + (abs(q - 0.5) > abs(first - 0.5))


def fit(stats):
    if (
        stats.shape[-2:] != (12, 2)
        or not np.isfinite(stats).all()
        or (stats[..., 0] < 0).any()
    ):
        raise ValueError("Invalid moments")

    def weight(ab):
        return np.clip((ab[..., 1] + PENALTY) / (ab[..., 0] + PENALTY), 0.0, 1.0)

    alpha = weight(stats)
    single = np.broadcast_to(weight(stats.sum(-2, keepdims=True)), alpha.shape)
    return np.stack(
        [np.ones_like(alpha), alpha, (alpha >= 0.5).astype(float), single], -2
    )


def fold(stats, i):
    if len(stats) != 4 or i not in range(4):
        raise ValueError("Missing panel")
    # Sum only training panels, without cancellation against a full-sample sum.
    selected = stats[[k for k in range(4) if k != i]]
    return fit(selected.sum((0, 1, 2, 3)) / 4)


def pool(first, pred, lag, y, mass, weights, ix, masks):
    h, b, k = ix
    d = pred - first
    z = cells(first, pred, lag)
    # Two environments, four family blocks followed by six guard windows.
    out = np.zeros((2, 2, 10, 12, 2))
    scale = weights[h, b] / 5
    rows = np.stack([masks[n][h, k] for n in score.WINDOWS])
    residual = y[h, k] - first
    for u in range(2):
        w = mass[u].T * scale
        for l, term in enumerate((d * d, d * residual)):
            vals = (term * w).ravel()
            group = z + 12 * (h // 32)
            out[:, u, :4, :, l] = np.bincount(
                group.ravel(), vals, minlength=96
            ).reshape(2, 4, 12)
            env = (z + 12 * (h // 128)).ravel()
            for j, mask in enumerate(rows):
                out[:, u, 4 + j, :, l] = np.bincount(
                    env, vals * np.tile(mask, 3), minlength=24
                ).reshape(2, 12)
    np.testing.assert_allclose(out[:, :, :4].sum(2), out[:, :, 4], atol=1e-12, rtol=0)
    return out


class Capture:
    def __init__(self):
        self.stats = np.zeros((4, 2, 2, 2, 2, 10, 3, 12, 2))
        self.counts = np.zeros((4, 2, 6))
        self.original = m.accumulate
        self.load = m.risk.load
        self.seen = 0

    def archive(self, train):
        assert not train
        result = self.load(train)
        _, self.docs, self.labels, _, _ = result
        return result

    def accumulate(self, pred, first, mass, weights, index):
        v = self.original(pred, first, mass, weights, index)
        i, t, j, seed = np.unravel_index(self.seen, (4, 2, 2, 5))
        self.seen += 1
        h, _, k = index
        y, masks = self.labels[i]
        if t == j == seed == 0:
            self.counts[i] = np.stack(
                [masks[n].reshape(2, -1).sum(1) for n in score.WINDOWS], 1
            )
        lag = k - self.docs[i]["steps"][h, 5] - 2
        np.testing.assert_array_equal(first, self.docs[i]["one"][t][index])
        for a, col in enumerate((7, 8, 10)):
            self.stats[i, :, t, :, j, :, a] += pool(
                first, pred[:, col], lag, y, mass, weights[0] + weights[1], index, masks
            )
        return v

    def gather(self):
        with (
            patch.object(m.risk, "load", self.archive),
            patch.object(m, "accumulate", self.accumulate),
        ):
            replay.run([0, 1, 2, 3])
        assert self.seen == 80
        return self.stats, self.counts


def report(stats, counts):
    expected = replay.references()
    alpha = np.stack([fold(stats[..., 4, :, :, :], i) for i in range(4)])
    assert alpha.shape == (4, 2, 3, 4, 12)
    a, b = stats[..., 0], stats[..., 1]

    def apply(z):
        return np.einsum("petujwrk,pjrnk->petujwrn", 2 * b, z) - np.einsum(
            "petujwrk,pjrnk->petujwrn", a, z * z
        )

    gains = apply(alpha)
    blocks = gains[..., :4, :, :] / (32 * 64)
    reference = np.stack(
        [
            [
                expected[e + "/" + s + "/initial"][..., list(OLD)]
                for s in score.SCHEDULES
            ]
            for e in score.ENVS
        ]
    )
    ref = reference.reshape(2, 2, 4, 4, 2, 2, 3).transpose(2, 0, 1, 4, 5, 3, 6)
    err = float(abs(blocks[..., 0] - ref).max())
    assert err < 1e-12, err
    guards = (
        gains[..., 4:, :, :].sum(0) / counts.sum(0)[:, None, None, None, :, None, None]
    )
    means = blocks.mean((0, 1, 2, 3, 5))
    np.testing.assert_allclose(
        guards[:, :, :, :, 0].mean((0, 1, 2)), means, atol=1e-12, rtol=0
    )
    harm = (guards[:, :, :, :, 1:] < -1e-12).sum((0, 1, 2, 4))
    checks = np.stack(
        [
            *means[:, 0, [0, 3, 2]].T,
            means[:, 1, 1],
            means[:, 2, 1],
            np.full(2, score.TARGET),
        ],
        1,
    )
    differences = means[:, 0, 1, None] - checks
    return {
        "run": 5478,
        "registration": REG,
        "source": "R5264 reused",
        "replay": replay.LOCK,
        "baselineError": err,
        "folds": 4,
        "penalty": PENALTY,
        "modes": MODES,
        "readouts": READS,
        "arms": score.ARMS,
        "windows": score.WINDOWS,
        "means": means.tolist(),
        "harm": harm.tolist(),
        "alpha": alpha.tolist(),
        "guards": guards.tolist(),
        "counts": counts.tolist(),
        "blocks": blocks.tolist(),
        "vs": ["always", "global", "hard", "offSoft", "direct2Soft", "target"],
        "difference": differences.tolist(),
        "firstGain": 0.0,
        "axes": {
            "means": "backbone readout mode",
            "alpha": "excludedPanel backbone readout mode cell",
            "blocks": "panel environment schedule error backbone family readout mode",
            "guards": "environment schedule error backbone window readout mode",
        },
        "pass": bool((differences > 0).all() and not harm[:, 0, 1].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    doc = report(*Capture().gather())
    if not DEST.exists():
        with DEST.open("x") as fp:
            print(json.dumps(doc, sort_keys=True, allow_nan=False), file=fp)
    assert json.loads(DEST.read_text()) == json.loads(json.dumps(doc))
    print(m.f.pred.sha(DEST), doc["means"], doc["pass"])
