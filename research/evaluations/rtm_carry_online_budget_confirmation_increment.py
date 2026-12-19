"""R5484. Cross-fit incremental relation residuals over a direct baseline."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_side as side

cache = side.cache
REG = "e9f9f6fa0b36935c4c1358af0f6727b13e226895"
LOCK = "c1046b50202ca40479a2c9e2e74a40aa2e495eb340c02aa791d74b1bdb72f5e8"
DEST = cache.ROOT / "rtm-autoresearch-5484-confirmation-increment.json"
MODES = (
    "joint",
    "direct",
    "rotateLeft",
    "rotateRight",
    "mean",
    "centered",
    "removed",
    "single",
)
LOW = np.array([0.0, -2.0, -2.0])
HIGH = np.full(3, 2.0)
START = np.array([1.0, 1.0, 0.0])
PENALTY = 0.05


def solve(matrix, rhs):
    if (
        matrix.shape != (3, 3)
        or rhs.shape != (3,)
        or not np.isfinite(matrix).all()
        or not np.isfinite(rhs).all()
        or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
        or np.linalg.eigvalsh(matrix).min() <= 0
    ):
        raise ValueError("Expected positive definite system")
    best = np.inf
    for face in product([-1, 0, 1], repeat=3):
        free = np.array(face) == 0
        x = np.where(np.array(face) < 0, LOW, HIGH)
        if free.any():
            x[free] = np.linalg.solve(
                matrix[np.ix_(free, free)],
                rhs[free] - matrix[np.ix_(free, ~free)] @ x[~free],
            )
        if (x < LOW).any() or (x > HIGH).any():
            continue
        score = x @ (matrix @ x - 2 * rhs)
        if score < best:
            best = score
            answer = x
    residual = np.max(
        abs(answer - np.clip(answer - (matrix @ answer - rhs), LOW, HIGH))
    )
    if residual > 1e-10:
        raise ArithmeticError(residual)
    return answer, residual


def views(m, o, x, p):
    r = m - o
    mean = np.broadcast_to(r.mean(0), r.shape)
    return (
        o - p,
        x - o,
        np.stack(
            [r, np.zeros_like(r), np.roll(r, -1, 0), np.roll(r, 1, 0), mean, r - mean]
        ),
    )


def paths(data, labels):
    h, _, k = data["index"]
    p = data["first"]
    res = labels["y"][h, k].astype(float) - p
    for j, s in np.ndindex(2, 5):
        m, o, x = data["pred"][j, s].transpose(1, 0, 2)
        w = data["mass"][s].transpose(0, 2, 1) * (data["weight"] / 5)
        yield j, p, res, w, *views(m, o, x, p)


def moments(data, labels):
    ab = np.zeros((2, 6, 3, 4))
    for j, _, y, w, a, b, c in paths(data, labels):
        scale = w.sum(0).ravel() / 4
        for n, col in enumerate(c):
            design = np.stack([a, b, col, np.broadcast_to(y, a.shape)]).reshape(4, -1)
            ab[j, n] += (design[:3] * scale) @ design.T
    return ab


def fold(stats, i):
    if len(stats) != 4 or i not in range(4):
        raise ValueError("Invalid fold")
    train = np.delete(stats, i, axis=0).sum(0)
    coef = np.zeros((2, len(MODES), 3))
    kkt = np.zeros((2, 6))
    for j, n in np.ndindex(2, 6):
        gram = train[j, n, :, :3]
        rhs = train[j, n, :, 3]
        coef[j, n], kkt[j, n] = solve(gram + PENALTY * np.eye(3), rhs + PENALTY * START)
    # Identical coefficients to the joint fit with the memory input removed.
    coef[:, 6, :2] = coef[:, 0, :2]
    ab = train[:, 1, :2].sum(1)
    single = np.clip((ab[:, 3] + PENALTY) / (ab[:, :2].sum(-1) + PENALTY), 0, 2)
    coef[:, 7, :2] = single[:, None]
    return coef, kkt


def deltas(a, b, c, coef):
    x = coef[:, :, None, None]
    total = x[:, 0] * a + x[:, 1] * b
    total[:6] += x[:6, 2] * c
    return total


def evaluate(data, labels, coef):
    group = side.groups(data, labels)
    total = np.zeros((2, 2, 20, len(MODES)))
    for j, p, y, w, a, b, c in paths(data, labels):
        delta = deltas(a, b, c, coef[j])
        gain = side.prev.gains(p, y, delta)[0]
        total[:, j] += group @ np.einsum("umn,lmn->unl", w, gain)
    return total


def summarize(values, labs):
    counts = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = values[..., :8, :].reshape(4, 2, 2, 2, 2, 4, -1).transpose(
        0, 4, 1, 2, 3, 5, 6
    ) / (32 * 64)
    guards = (
        values[..., 8:, :].sum(0).reshape(2, 2, 2, 2, 6, -1).transpose(3, 0, 1, 2, 4, 5)
        / counts[:, None, None, None, :, None]
    )
    harm = (guards[:, :, :, :, 1:] < -1e-12).sum((0, 1, 2, 4))
    means = blocks.mean((0, 1, 2, 3, 5))
    np.testing.assert_allclose(
        guards[:, :, :, :, 0].mean((0, 1, 2)), means, atol=1e-12, rtol=0
    )
    return {
        "counts": counts,
        "blocks": blocks,
        "guards": guards,
        "harm": harm,
        "means": means,
        "byEnvironment": guards[:, :, :, :, 0].mean((1, 2)),
        "byPanel": blocks.mean((1, 2, 3, 5)),
    }


def report(root):
    assert sha256(side.DEST.read_bytes()).hexdigest() == LOCK
    meta, _, base, labs, load = side.dataset(root)
    stats = np.stack(
        [sum(moments(load(i, t), labs[i]) for t in range(2)) for i in range(4)]
    )
    coef, kkt = map(np.stack, zip(*(fold(stats, i) for i in range(4)), strict=True))
    values = np.stack(
        [[evaluate(load(i, t), labs[i], coef[i]) for t in range(2)] for i in range(4)]
    )
    out = summarize(values, labs)
    errors = {
        k: float(abs(out[k][..., 7] - np.asarray(base[k])[..., 2, 0]).max())
        for k in ("blocks", "guards", "harm")
    }
    errors["alpha"] = float(
        abs(coef[:, :, 7, 0] - np.asarray(base["alpha"])[:, :, 2, 0, 0]).max()
    )
    assert max(errors.values()) < 1e-12
    means = out["means"]
    checks = [1, 6, 2, 3, 4, 7]
    diff = means[:, 0, None] - np.column_stack(
        [means[:, checks], np.full(2, meta["target"])]
    )
    return {
        "run": 5484,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "modes": MODES,
        "arms": meta["arms"],
        "windows": meta["windows"],
        "errors": errors,
        "moments": stats.tolist(),
        "coef": coef.tolist(),
        "kkt": kkt.tolist(),
        "penalty": PENALTY,
        **{k: v.tolist() for k, v in out.items()},
        "axes": {
            "blocks": "panel environment schedule error backbone family mode",
            "guards": "environment schedule error backbone window mode",
            "means": "backbone mode",
            "coef": "excludedPanel backbone mode (a,b,c)",
            "moments": "panel backbone fittedMode input (a,b,c,residual)",
        },
        "vs": [*[MODES[i] for i in checks], "target"],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not out["harm"][:, 0].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    doc = report(parser.parse_args().root)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
