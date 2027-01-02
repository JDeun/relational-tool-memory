"""R5375. Paired changes in incremental value after matching training allocations."""

import hashlib
import json
from pathlib import Path

import numpy as np

REG = "bdf1198b698ace1d99fcc058106d7d491c3024a3"
LOCK = "b4f98737c604f4628e0b814d352653158417c7645202a8e1712f560997985d34"
ROOT = Path(__file__).resolve().parents[1] / "results"
ENVS = ("usual", "shifted")
SCHEDULES = ("alarm", "fourth")
CONTROL = ("off", "common", "direct", "other")
SEEDS = (530601, 530602)
DRAWS = 20000


def diffs(x, names):
    if (
        len(set(names)) != len(names)
        or x.shape[-1] != len(names)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid forecasts")

    def col(n):
        return x[..., names.index(n)]

    delta = col("matched") - col("old_blend")
    return np.stack([delta - (col(c) - col("old_" + c)) for c in CONTROL], -1)


def overall(x):
    return np.concatenate([x, x.mean(0, keepdims=True)])


def intervals(blocks):
    if blocks.shape != (2, 4, 4, 2, 4) or not np.isfinite(blocks).all():
        raise ValueError("Expected paired blocks")
    boot = []
    for seed, x in zip(SEEDS, blocks, strict=True):
        w = (
            np.random.default_rng(seed)
            .multinomial(4, [0.25] * 4, (DRAWS, 4))
            .transpose(0, 2, 1)
        )
        boot.append((w.reshape(-1, 16) @ x.reshape(16, -1) / 16).reshape(DRAWS, 2, 4))
    draws = overall(np.stack(boot))
    avg = overall(blocks.mean((1, 2)))
    se = draws.std(1, ddof=1)
    ok = np.ptp(blocks, axis=1).max(1) > 0
    ok = np.concatenate([ok, ok.any(0, keepdims=True)]) & (se > 0)
    z = np.divide(
        abs(draws - avg[:, None]),
        se[:, None],
        out=np.zeros_like(draws),
        where=ok[:, None],
    )
    crit = float(np.quantile(z.max((0, 2, 3)), 0.95, method="higher"))
    return avg, se, ok, crit


def report(path=ROOT / "rtm-autoresearch-5374-stream-matched.json"):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == LOCK
    d = json.loads(raw)
    assert d["run"] == 5374 and d["draws"] == DRAWS and tuple(d["seeds"]) == SEEDS
    names = d["methods"]

    def panel(k):
        return np.stack(
            [[d[k][e + "/" + s + "/initial"] for s in SCHEDULES] for e in ENVS]
        )

    pairs = diffs(panel("blocks"), names).mean((1, 3)).reshape(2, 4, 4, 2, 4)
    avg, se, ok, c = intervals(pairs)
    means = panel("gains")[:, :, 0].mean((1, 2))
    err = float(abs(avg - overall(diffs(means, names))).max())
    assert err < 1e-12 and avg.shape == (3, 2, 4)
    results = {}
    for i, e in enumerate((*ENVS, "both")):
        for j, arm in enumerate(d["arms"]):
            group = {}
            for k, label in enumerate(CONTROL):
                m = float(avg[i, j, k])
                r = float(c * se[i, j, k])
                group[label] = [m, m - r, m + r] if ok[i, j, k] else [m, None, None]
            results.setdefault(e, {})[arm] = group
    return {
        "run": 5375,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "draws": DRAWS,
        "seeds": SEEDS,
        "arms": d["arms"],
        "controls": CONTROL,
        "error": err,
        "critical": c,
        "results": results,
        "positive": int((ok & (avg > c * se)).sum()),
        "negative": int((ok & (avg < -c * se)).sum()),
        "pass": bool((ok & (avg > c * se)).all()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
