"""R2185. Distinguish policy agreement, equivalence and incremental benefit."""

import json
import sys

import numpy as np
import rtm_carry_online_current_distill_delayed as frozen
import torch

previous = frozen.distill.previous
review = frozen.trial.score.review
MARGIN = 2e-5


def assess(rows):
    joint = rows["joint"]
    lo, hi = joint["net"]["bounds"]
    return {
        "prediction": joint["agreement"] >= 0.95 and lo <= 0 <= hi,
        "equivalent": lo >= -MARGIN and hi <= MARGIN,
        "incremental": min(v["net"]["bounds"][0] for v in rows.values()) > 0
        and min(joint[k]["mean"] for k in ("change", "fault")) >= 0,
    }


def report(lock):
    model = frozen.model
    assert (
        model.sha(frozen.PATH) == lock
        and model.sha(previous.ANCHOR) == previous.REFERENCE
    )
    with np.load(frozen.PATH) as f:
        source = str(f["source"])
        d = frozen.policies(source)
        for k, v in d.items():
            np.testing.assert_array_equal(f[k], v)
        assert f["errors"].shape == (216,) and f["errors"].max() < 1e-9
        with np.load(previous.ANCHOR) as a:
            for k in ("steps", "flips"):
                np.testing.assert_array_equal(f[k], a[k])
            p, start, choices = (
                np.concatenate([a[k][:1], f[k]])
                for k in ("forecast", "start", "choices")
            )
    raw, masks = review.previous.risks(p)
    net = review.paid(raw[None], start)[0]
    draws = review.paired.draws()
    rows = {}
    for i, k in enumerate(frozen.NAMES, 1):
        row = review.previous.contrast(raw[i] - raw[0], draws, masks)
        row["net"] = review.paired.estimate(net[i] - net[0], draws, masks["all"])
        row["agreement"] = float(
            ((choices[i] == choices[0]) @ review.select.WEIGHT).mean()
        )
        rows[k] = row
    return {
        "run": 2185,
        "source": lock,
        "tables": source,
        "anchor": previous.REFERENCE,
        "names": ["internal", *frozen.NAMES],
        "brier": raw.mean((1, 2, 3)).tolist(),
        "costAdjusted": net.mean((1, 2, 3)).tolist(),
        "rates": ((choices >= 0) @ review.select.WEIGHT).mean(-1).tolist(),
        "margin": MARGIN,
        "primary": rows,
        "gates": assess(rows),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
