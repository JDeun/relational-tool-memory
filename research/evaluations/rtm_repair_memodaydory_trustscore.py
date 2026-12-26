"""Post-seal SQLite replay. The only uncertainty unit is a paired history."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_trust import ARMS, POLICIES, REG


def score(seal, truth):
    flip = np.random.default_rng(975801).integers(2, size=8)
    order = seal["order"]
    targets = (truth[..., order] < 0) == flip
    answers = seal["pred"]
    right = answers == targets[:, None, :, None, :, :]
    by_history = right.sum((-1, -2)).mean(4)
    mean = by_history.mean(2)
    stale = by_history[..., 1]
    delta = np.concatenate((stale[3] - stale[2], stale[3, 3:4] - stale[3, 1:3]))
    n = len(truth)
    draw = np.random.default_rng(975905).integers(n, size=(4096, n))
    samples = np.stack([d[draw].mean(axis=1) for d in delta])
    ci = np.quantile(samples, (0.025, 0.975), axis=1).transpose(1, 2, 0)
    effect = delta.mean(1)
    passed = (ci[:, 1, 0] > 0) & (effect[:, 1] > 0) & (effect.min(1) >= 0)
    source = seal["side"] == (truth[:, None, :, None, order] < 0)
    different = seal["pick"][1] != seal["pick"][0]
    saved = right[3] & ~right[2]
    lost = right[2] & ~right[3]
    return {
        "mean": mean,
        "delta": effect,
        "ci": ci,
        "passed": passed,
        "sourceHits": source.sum((-1, -2)).mean((0, 2)),
        "changedPicks": different.sum(-1).mean((1, 3)),
        "rescued": saved.sum((-1, -2)).mean((1, 3)),
        "harmed": lost.sum((-1, -2)).mean((1, 3)),
    }


def paths(folder, digest, source):
    seal = io.load(folder / "seal.json", digest)
    meta = json.loads((folder / "seal.json").read_text())
    if (
        meta["registration"] != REG
        or meta["arms"] != list(ARMS)
        or meta["policies"] != list(POLICIES)
    ):
        raise ValueError("Wrong registration")
    bank = io.load(folder / "measure.json", meta["sources"][0])
    raw = io.load(source / "adaptive.json", meta["sources"][1])
    return bank, raw, seal


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    bank, raw, seal = paths(folder, sys.argv[2], Path(sys.argv[3]))
    out = score(seal, bank["truth"])
    print(
        json.dumps(
            {
                "seal": sys.argv[2],
                "arms": ARMS,
                "policies": POLICIES,
                "layout": "Mean hits per 32 by policy, arm, copy, phase. Delta and CI by four weighted vs margin arms then two weighted RTM vs weighted X and Z, by copy. Paired histories only.",
                "seed": 975905,
                "metrics": {k: v.tolist() for k, v in out.items()},
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
