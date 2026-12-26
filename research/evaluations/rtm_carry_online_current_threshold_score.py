"""R2181. Compare losses of matched policies without averaging their predictions."""

import json
import sys

import numpy as np
import rtm_carry_online_current_threshold_delayed as frozen
import torch

review = frozen.trial.score.review


def mix(raw, alpha):
    return np.stack((raw[0], raw[1], alpha * raw[2] + (1 - alpha) * raw[3]))


def report(lock):
    assert frozen.model.sha(frozen.PATH) == lock
    with np.load(frozen.PATH) as f:
        source = str(f["source"])
        data = frozen.policies(source)
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
        assert f["errors"].shape == (216,) and f["errors"].max() < 1e-9
        q = f["forecast"]
    with np.load(frozen.ANCHOR) as f:
        p = np.concatenate([f["forecast"][:1], q])
        start = np.concatenate([f["start"][:1], data["start"]])
    raw, masks = review.previous.risks(p)
    net = review.paid(raw[None], start)[0]
    alpha = float(data["alpha"])
    raw, net = mix(raw, alpha), mix(net, alpha)
    np.testing.assert_allclose(
        (raw[2] - raw[0]).mean(), (net[2] - net[0]).mean(), atol=1e-14, rtol=0
    )
    rows = {}
    draws = review.paired.draws()
    for i, k in enumerate(("trained", "matched"), 1):
        row = review.previous.contrast(raw[i] - raw[0], draws, masks)
        row["net"] = review.paired.estimate(net[i] - net[0], draws, masks["all"])
        rows[k] = row
    return {
        "run": 2181,
        "source": lock,
        "optimum": source,
        "anchor": frozen.REFERENCE,
        "alpha": alpha,
        "target": float(data["target"]),
        "calls": data["calls"].tolist(),
        "cuts": data["cuts"].tolist(),
        "names": ["internal", "trained", "matched"],
        "brier": raw.mean((1, 2, 3)).tolist(),
        "costAdjusted": net.mean((1, 2, 3)).tolist(),
        "primary": rows,
        "pass": all(v["net"]["bounds"][0] > 0 for v in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
