"""R5381. Guard-first grouped selection of a historical two-regime trust layer."""

import json

import numpy as np
import rtm_carry_online_budget_stream_ceiling as solver

REG = "936a9c5ad7e14f0ae02fd4c3e24bb904e15bf28c"
LOCK = "0aec377e27d8fe99a32bed5b75532cbb0853db7845931bad518a5cd31bfd13af"
GRID = (0.0, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, "common")


def penalty(row):
    # Negative penalty. At (1,0,...,0) it must vanish exactly in real arithmetic.
    _, v, _, _, d = solver.unpack(row)
    p = np.zeros_like(row)
    p[0] = -v.sum()
    k = p[1:].reshape(2, 74)
    k[:, 0] = 2 * v
    k[:, 1] = v
    k[:, 50:] = d.mean(1, keepdims=True)
    return p


def train(rows):
    if rows.ndim != 2 or rows.shape[1] != 149 or not np.isfinite(rows).all():
        raise ValueError("Invalid training rows")
    q = rows.mean(0)
    p = penalty(q)
    tables = []
    for lam in GRID[:-1]:
        row = q + lam * p
        z, upper, _ = solver.peak(row)
        assert abs(upper - row @ solver.features(z)) < 1e-12
        tables.append(z)
    common = np.zeros((2, 25))
    common[:, 0] = 1.0
    tables.append(common)
    return np.stack(tables)


def choose(losses, means):
    if (
        means.shape != (len(GRID),)
        or means.shape != losses.shape
        or not np.isfinite(means).all()
    ):
        raise ValueError("Invalid grid")
    eligible = np.flatnonzero(losses == losses.min())
    best = means[eligible].max()
    return int(eligible[best - means[eligible] <= 1e-12][-1])


def fit(rows, counts):
    if (
        rows.shape != (4, 2, 2, 2, 6, 149)
        or counts.shape != (4, 2, 6)
        or (counts.sum(0) <= 0).any()
    ):
        raise ValueError("Invalid archive")
    assert (counts[:, :, 0] == 8192).all()
    overall = rows[:, :, :, :, 0].mean((1, 2, 3)) / 8192
    folds = []
    held = []
    for i, v in enumerate(rows):
        tables = train(np.delete(overall, i, axis=0))
        folds.append(tables)
        coef = np.stack([solver.features(z) for z in tables])
        held.append(v @ coef.T)
    cv = np.sum(held, axis=0) / counts.sum(0)[:, None, None, :, None]
    loss = (cv[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    means = cv[:, :, :, 0].mean((0, 1, 2))
    idx = choose(loss, means)
    final = train(overall)
    result = rows.sum(0) @ solver.features(final[idx]) / counts.sum(0)[:, None, None, :]
    return {
        "selected": GRID[idx],
        "index": idx,
        "means": means.tolist(),
        "losses": loss.tolist(),
        "held": cv.tolist(),
        "point": final[idx].tolist(),
        "raw": final[0].tolist(),
        "foldPoints": np.array(folds)[:, idx].tolist(),
        "fitted": result.tolist(),
    }


def report(path=solver.ROOT / "rtm-autoresearch-5380-stream-archive.json"):
    d = solver.read(path, LOCK)
    assert d["run"] == 5380 and d["methods"][0] == "odds"
    raw = np.asarray(d["terms"])
    first = np.asarray(d["scores"])[..., 0]
    assignments = {}
    for j, name in enumerate(d["arms"]):
        rows = np.concatenate(
            [first[..., j, None], raw[..., j, :, :].reshape(*raw.shape[:5], 148)],
            axis=-1,
        )
        assignments[name] = fit(rows, np.asarray(d["counts"]))
    return {
        "run": 5381,
        "registration": REG,
        "source": LOCK,
        "train": d["train"],
        "arms": d["arms"],
        "grid": GRID,
        "models": assignments,
        "rates": d["rates"],
        "windows": d["windows"],
        "schedules": d["schedules"],
        "env": d["env"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
