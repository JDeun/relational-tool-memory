"""R5287. Inspect sensitivity to complete matched blocks without extra observations."""

import hashlib
import json
from pathlib import Path

import numpy as np

REG = "e22d10b0d066e72c08c000b9b66a35df72ee3c0c"
ROOT = Path(__file__).resolve().parents[1] / "results"
ARMS = ("Qwen4388", "Qwen4476")
ENVS = ("usual", "shifted")
CLOCKS = ("alarm", "fourth")
EPS = 1e-14


def sensitivity(groups):
    if (
        groups.ndim != 2
        or not np.isfinite(groups).all()
        or groups.shape[1] < 2
        or len(groups) not in (1, 2)
    ):
        raise ValueError("Expected one or two strata with equal size")
    # Within one stratum, dropping its largest entries minimizes the remainder.
    worst = (
        np.cumsum(np.sort(groups, axis=1), axis=1) / np.arange(1, groups.shape[1] + 1)
    )[:, ::-1]
    worst = worst[0] if len(groups) == 1 else (worst[0, :, None] + worst[1]) / 2
    count = np.indices(worst.shape).sum(axis=0)
    fails = count[worst <= EPS]
    return {
        "gain": float(groups.mean()),
        "positive": int((groups > EPS).sum()),
        "n": groups.size,
        "oneMin": float(worst[count == 1].min()),
        "break": int(fails.min()) if fails.size else None,
    }


def read(tag):
    data = (ROOT / f"rtm-autoresearch-{tag}.json").read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def report():
    a, ah = read("5282-paired-anchor")
    b, bh = read("5286-paired-bilinear")
    assert b["anchor"] == ah and a["source"] == b["source"]
    x, y = [np.asarray(d["jack"]) for d in (a, b)]
    assert x.shape == y.shape == (4, 2, 128, 2, 2, 7)
    names = a["methods"][1:] + ["bilinear"]
    assert names[1] == "direct" and b["methods"][2] == "bilinear"
    rest = [0, 2, 3, 4, 5, 6]
    np.testing.assert_allclose(x[..., rest], y[..., rest], atol=1e-12, rtol=0)
    z = np.concatenate([x, y[..., 1:2]], axis=-1)
    groups = (
        z.reshape(4, 2, 4, 32, 2, 2, 8)
        .mean(3)
        .transpose(1, 4, 5, 0, 2, 3)
        .reshape(2, 2, 8, 16, 2)
    )
    results = {}
    errors = []
    decisions = {}
    for j, arm in enumerate(ARMS):
        table = {}
        for m, method in enumerate(names):
            row = {}
            for e, env in enumerate(ENVS):
                for t, clock in enumerate(CLOCKS):
                    row[f"{env}/{clock}/all"] = sensitivity(
                        groups[e : e + 1, j, m, :, t]
                    )
            row["pooled"] = sensitivity(groups[:, j, m].mean(-1))
            src = b if method == "bilinear" else a
            for k, r in row.items():
                errors.append(
                    abs(src["results"][k][arm][method]["estimate"] - r["gain"])
                )
            table[method] = row
        results[arm] = table
        decisions[arm] = {
            m: sum(r["oneMin"] > EPS for k, r in table[m].items() if k != "pooled")
            for m in ("anchor", "direct", "bilinear", "sham")
        }
    assert len(errors) == 80 and max(errors) < 1e-12
    return {
        "run": 5287,
        "exploratory": True,
        "registration": REG,
        "sources": [ah, bh],
        "environments": ENVS,
        "schedules": CLOCKS,
        "arms": ARMS,
        "methods": names,
        "maxError": max(errors),
        "groups": groups.tolist(),
        "results": results,
        "surviving": decisions,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
