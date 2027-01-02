"""R5384. Select one shared regularizer per method across two order ranges."""

import json

import numpy as np
import rtm_carry_online_budget_stream_regularized as base

REG = "0352f40aed5dc4b4fdaca7e94abea83ff8f65a30"
LOCK = "3cef6ca81b6a632d7cb1f6684907ebfb83bff21a251f16cdcccabfc79bec2dd4"
PREV = "b79fb66f49d2a02a8d865cab0a769a9bf1d81d2ffa8a02335b952ffed255376b"


def predictions(rows, tables):
    if rows.shape[-2:] != (2, 149) or tables.shape != (2, 7, 2, 25):
        raise ValueError("Expected two ranges with seven paired models")
    return sum(
        rows[..., b, :] @ np.stack([base.solver.features(q) for q in group]).T
        for b, group in enumerate(tables)
    )


def fit(rows, counts, prior):
    if (
        rows.shape != (4, 2, 2, 2, 6, 2, 149)
        or counts.shape != (4, 2, 6)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid grouped archive")
    assert (counts[:, :, 0] == 8192).all() and (counts.sum(0) > 0).all()
    overall = rows[:, :, :, :, 0].mean((1, 2, 3)) / 8192
    held = []
    points = []
    for i, fold in enumerate(rows):
        rest = np.delete(overall, i, axis=0)
        split = np.stack([base.train(rest[:, b]) for b in range(2)])
        points.append(split)
        separate = predictions(fold, split)
        inverted = predictions(fold, split[::-1])
        # Use the full precision archived no-split fit, independently of regrouping.
        pooled = prior[i]
        common = predictions(fold, np.stack([pooled, pooled]))
        held.append(np.stack([separate, inverted, common]))
    cv = np.sum(held, axis=0) / counts.sum(0)[None, :, None, None, :, None]
    losses = (cv[:, :, :, :, 1:] < -1e-12).sum((1, 2, 3, 4))
    means = cv[:, :, :, :, 0].mean((1, 2, 3))
    idx = base.choose(losses[0], means[0])
    final = np.stack([base.train(overall[:, b]) for b in range(2)])
    fitted = predictions(rows.sum(0), final)[..., idx] / counts.sum(0)[:, None, None, :]
    return {
        "selected": base.GRID[idx],
        "index": idx,
        "point": final[:, idx].tolist(),
        "held": cv.tolist(),
        "losses": losses.tolist(),
        "means": means.tolist(),
        "foldPoints": np.array(points)[:, :, idx].tolist(),
        "fitted": fitted.tolist(),
    }


def training_rows(d, j):
    raw = np.asarray(d["terms"])[..., j, :, :]
    constant = np.asarray(d["scores"])[..., j, 0]
    return np.concatenate(
        [constant[..., None], raw.reshape(*constant.shape, 148)], axis=-1
    )


def report(path=base.solver.ROOT / "rtm-autoresearch-5383-stream-interval.json"):
    d = base.solver.read(path, LOCK)
    prev = base.solver.read(
        base.solver.ROOT / "rtm-autoresearch-5381-stream-regularized.json", PREV
    )
    src = base.solver.read(
        base.solver.ROOT / "rtm-autoresearch-5380-stream-archive.json", base.LOCK
    )
    assert (
        d["source"] == prev["source"] == base.LOCK
        and d["train"] == prev["train"] == src["train"]
    )
    assert d["groups"] == ["outside", "inside"] and d["arms"] == prev["arms"]
    assignments = {}
    error = 0.0
    for j, arm in enumerate(d["arms"]):
        old = training_rows(src, j)
        overall = old[:, :, :, :, 0].mean((1, 2, 3)) / 8192
        prior = [base.train(np.delete(overall, i, axis=0)) for i in range(4)]
        split = training_rows(d, j)
        result = fit(split, np.asarray(d["counts"]), prior)
        baseline = prev["models"][arm]
        error = max(
            error, float(abs(np.asarray(result["held"][2]) - baseline["held"]).max())
        )
        assignments[arm] = result
    assert error < 1e-12, error
    return {
        "run": 5384,
        "registration": REG,
        "sources": [LOCK, PREV, base.LOCK],
        "train": d["train"],
        "arms": d["arms"],
        "groups": d["groups"],
        "grid": base.GRID,
        "policies": ["split", "inverted", "pooled"],
        "rates": d["rates"],
        "env": d["env"],
        "schedules": d["schedules"],
        "windows": d["windows"],
        "models": assignments,
        "error": error,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
