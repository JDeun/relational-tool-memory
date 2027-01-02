"""R5363. Certify a mean-score ceiling under each single safety constraint."""

import hashlib
import json
from pathlib import Path

import numpy as np

REG = "4c491db7cbe686e4cf728240fb51fc9cd85fdfd0"
LOCK = "a2b2285d54fc190e88ca72d10a570cd047437d8e0a7f8f7b2d70d665cd2acc46"
SOURCE = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rtm-autoresearch-5360-stream-information-score.json"
)


def frontier(v, g):
    if not (
        v.ndim == 1
        and v.shape == g.shape
        and np.isfinite([v, g]).all()
        and (g >= 0).any()
    ):
        raise ValueError("One feasible finite action required")
    neg = np.flatnonzero(g < 0)
    pos = np.flatnonzero(g > 0)
    valid = np.flatnonzero(g >= 0)
    first = int(valid[v[valid].argmax()])
    second, weight = first, 1.0
    best = float(v[first])
    if len(neg) and len(pos):
        left = g[neg, None]
        right = g[pos]
        w = right / (right - left)
        obj = w * v[neg, None] + (1 - w) * v[pos]
        r, c = np.unravel_index(obj.argmax(), obj.shape)
        if obj[r, c] > best:
            first, second = int(neg[r]), int(pos[c])
            best, weight = float(obj[r, c]), float(w[r, c])
    penalty = float(max(0.0, ((v[neg] - best) / -g[neg]).max(initial=0)))
    bound = float((v + penalty * g).max())
    achieved = weight * v[first] + (1 - weight) * v[second]
    slack = weight * g[first] + (1 - weight) * g[second]
    assert 0 <= weight <= 1 and slack >= -1e-12 and abs(achieved - best) < 1e-12
    assert abs(bound - best) < 1e-12
    return {
        "actions": [first, second],
        "weight": weight,
        "achieved": float(achieved),
        "slack": float(slack),
        "penalty": penalty,
        "bound": bound,
    }


def report(path=SOURCE):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == LOCK
    d = json.loads(raw)
    methods = d["methods"]
    labels = [a + "/" + m for a in d["allocations"] for m in methods]
    assert len(set(labels)) == 144 and methods[1:4] == ["direct", "other", "off"]
    rivals = [i for i in range(len(labels)) if i % len(methods) in (1, 2, 3)]
    assert len(rivals) == 24
    results = {}
    for j, arm in enumerate(d["arms"]):
        average = []
        protected = {}
        for key, table in d["gains"].items():
            z = np.array(table)[:, :, :, j, :]
            assert z.shape == (8, 6, 2, 18)
            np.testing.assert_allclose(
                z[:, 0],
                np.array(d["blocks"][key])[:, :, :, j].mean(1),
                atol=1e-12,
                rtol=0,
            )
            for r, rate in enumerate(d["rates"]):
                average.append(z[:, 0, r].ravel())
                for k, window in enumerate(d["windows"][1:], 1):
                    protected[f"{key}/{rate}/{window}"] = z[:, k, r].ravel()
        assert len(average) == 8 and len(protected) == 40
        v = np.mean(average, axis=0)
        target = int(rivals[v[rivals].argmax()])
        rows = {key: frontier(v, g) for key, g in protected.items()}
        tight = min(rows, key=lambda k: rows[k]["bound"])
        gap = float(v[target] - rows[tight]["bound"])
        results[arm] = {
            "target": target,
            "mean": v.tolist(),
            "tight": tight,
            "gap": gap,
            "rows": rows,
            "impossible": gap > 1e-12,
        }
    return {
        "run": 5363,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "labels": labels,
        "results": results,
        "bothImpossible": all(v["impossible"] for v in results.values()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
