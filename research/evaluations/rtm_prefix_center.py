"""R5885. Remove the signed preference already present before description content."""

import numpy as np
import rtm_prefix_blend as blend
import rtm_prefix_locks as locks

plan = blend.plan
io = plan.io
REG = "c8434350327910311060b285a9919ff36fee1752"
INPUT = locks.PINS[5873]
DEST = plan.data.file(5885, "center-plan")
SIGNALS = ("average", "centered", "content", "header", "lastCentered", "ridge")
ARMS = ("centeredMix", "direct", "ridgeMix", "originalMix")


def features(v):
    perm = plan.data.old.orders()[1]
    n = v["counts"][:, 0]
    lengths = v["lengths"]
    tokens = v["tokens"]
    margins = v["margins"].astype(float)
    if (
        n.shape != (224,)
        or lengths.shape != n.shape
        or (n < 2).any()
        or (n >= lengths).any()
        or lengths.sum() != len(tokens)
        or margins.shape != tokens.shape
        or not np.isfinite(margins).all()
        or (np.abs(margins) > 1).any()
    ):
        raise ValueError("Invalid active span")
    split = lengths.cumsum()[:-1]
    ids = np.split(tokens, split)
    dev = np.flatnonzero(perm < 128)
    size = min(4, int(n[dev].min()))
    start = np.stack([ids[i][:size] for i in dev])
    mismatch = np.flatnonzero((start != start[0]).any(0))
    size = int(mismatch[0]) if len(mismatch) else size
    if not size:
        raise ValueError("No common heading")
    header = start[0, :size]
    rows = []
    for seq, x, k in zip(ids, np.split(margins, split), n, strict=True):
        if not np.array_equal(seq[:size], header) or k <= size or x[k:].any():
            raise ValueError("Changed heading, empty content or active suffix")
        gap = np.arctanh(np.clip(x[:k], -1 + 1e-6, 1 - 1e-6))
        rows.append([gap[size:].mean(), gap[:size].mean(), gap[-1]])
    pairs = plan.pred.ridge.grouped(np.array(rows), perm)
    return header.copy(), (pairs[:, 0] - pairs[:, 1]) / 2


def ridge(x, y):
    if (
        x.shape != (112, 3)
        or y.shape != (64,)
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Only three features and 64 development labels allowed")
    fits = []
    scores = np.zeros(len(x))
    for i in range(17):
        train = np.arange(64) // 4 != i
        rows = x[:64][train]
        scale = np.sqrt((rows**2).mean(0))
        scale = np.where(scale > 0, scale, 1.0)
        a = rows / scale
        fit = (
            np.linalg.solve(a.T @ a + np.eye(3), a.T @ (2 * y[train].astype(float) - 1))
            / scale
        )
        test = np.arange(len(x)) // 4 == i if i < 16 else np.arange(len(x)) >= 64
        scores[test] = x[test] @ fit
        fits.append(fit)
    return scores, np.stack(fits)


def prepare(v, base):
    header, x = features(v)
    fit, coef = ridge(x, plan.pred.Y)
    content, bias, last = x.T
    signals = np.stack(
        [blend.read_margin(v), content - bias, content, bias, last - bias, fit]
    )
    rows = [
        blend.fit(base, s) for s in (signals[1], np.zeros_like(fit), fit, signals[0])
    ]
    raw = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    schedule = plan.inspect.plan(raw["prob"])
    np.testing.assert_array_equal(schedule["mask"][:, 0], schedule["mask"][:, 1])
    raw.update(schedule)
    random = np.random.default_rng(586303).permutation(48) < 12
    raw["mask"] = np.stack([raw["mask"], np.broadcast_to(random, raw["mask"].shape)])
    return header, {**raw, "signals": signals, "features": x, "coef": coef}


def report():
    first = io.load(plan.DEST, INPUT)
    rows = []
    headers = []
    for i in range(2):
        _, v = plan.load(i)
        header, row = prepare(v, first["score"][i, 1])
        headers.append(header.tolist())
        np.testing.assert_array_equal(row["prob"][1], first["prob"][i, 1])
        rows.append(row)
    return {
        "run": 5885,
        "registration": REG,
        "models": plan.MODELS,
        "arms": ARMS,
        "source": INPUT,
        "signals": SIGNALS,
        "headers": headers,
        "rules": plan.RULES,
        "axes": "signals: model,signal,question. coef: model,held development tool (last fits all),raw feature. prob and mask use R5873 layout.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
