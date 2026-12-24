"""Train-only leave-one-situation-out Dory question/relation interactions."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_marginfit import PATHS, positive_solve
from rtm_repair_memodaydory_mistake_fit import inputs
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design

REG = "dd653cef37ab5e75f347a1f0133222099fb76050"
MODES = ("plain", "mixed", "drop")


def kernels(features, use):
    """Evaluate [1,u,r], [1,u,r/sqrt(2),q⊗r/sqrt(2)] and [1,u] implicitly."""
    x = np.asarray(features, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] % 2 != 1
        or x.shape[1] < 3
        or len(x) % 2
        or not np.isfinite(x).all()
        or not (x[:, -1] == 1).all()
        or use.shape != (len(x),)
        or use.dtype != np.bool_
        or not use.any()
        or not np.array_equal(use[::2], use[1::2])
    ):
        raise ValueError("Expected complete adjacent A/B pairs and a training mask")
    u, r = np.split(x[:, :-1], 2, axis=1)
    q = (u[::2] + u[1::2]) / 2 - u[use].mean(0)
    length = np.linalg.norm(q, axis=1, keepdims=True)
    if (length <= 1e-12).any():
        raise ValueError("Degenerate centered pair")
    q = np.repeat(q / length, 2, axis=0)
    common = 1 + u @ u.T
    delta = r @ r.T
    return np.stack([common + delta, common + delta * (1 + q @ q.T) * 0.5, common])


def predict(raw, y, group):
    """No held-out labels enter the relevant fit or the clipping decisions."""
    if (
        y.shape != (64,)
        or not np.isin(y, (0, 1)).all()
        or group.shape != (64,)
        or not np.array_equal(group[::2], group[1::2])
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
    ):
        raise ValueError("Expected eight complete paired training groups")
    scores = np.full((3, 3, 64), np.nan)
    norm = np.zeros_like(scores)
    scale = np.ones_like(scores)
    b = raw["base"].astype(float)
    jac = raw["pre"].astype(float)
    for fold in range(8):
        use = group != fold
        sign = 2 * y[use].astype(float) - 1
        target = 2 - sign * b[use]
        x = kernels(raw["x"], use)
        z = kernels(raw["z"], use)
        for i, K in enumerate((x, z, x)):
            g = np.ones((64, 1))
            if i == 2:
                j = jac[use]
                eig, v = np.linalg.eigh(j @ j.T)
                if eig[-4] <= 0:
                    raise ValueError("Insufficient writer rank")
                basis = (v[:, -4:].T @ j) / np.sqrt(eig[-4:, None])
                g = jac @ basis.T
            strength = 0.1 * np.square(g[use]).sum() / len(sign)
            d = g[use] * sign[:, None]
            for m, k in enumerate(K):
                h = k[np.ix_(use, use)] * (d @ d.T) + np.eye(len(sign)) * strength
                alpha = positive_solve(h, target)
                error = h @ alpha - target
                np.testing.assert_allclose(np.minimum(alpha, error), 0, atol=1e-8)
                shift = k[np.ix_(~use, use)] @ (d * alpha[:, None])
                if i == 2:
                    length = np.linalg.norm(shift @ basis, axis=1)
                    norm[i, m, ~use] = length
                    limit = raw["norm"][~use].astype(float) * 0.05
                    scale[i, m, ~use] = np.minimum(1, limit / np.maximum(length, 1e-12))
                scores[i, m, ~use] = (
                    b[~use] + (shift * g[~use]).sum(1) * scale[i, m, ~use]
                )
    out = {"scores": scores, "norm": norm, "scale": scale}
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Incomplete or nonfinite predictions")
    return out


def evaluate(base, y, arrays):
    s = arrays["scores"]
    good = (s > 0) == y
    old = (base > 0) == y
    conflict = y[::2] != y[1::2]
    mask = np.repeat(conflict, 2)

    def n(v):
        return v.sum(-1)

    both = good[..., ::2] & good[..., 1::2]
    hits = n(good)
    c = n(good[..., mask])
    f = n(good[..., ~mask])
    rescued = n(good & ~old)
    harmed = n(~good & old)
    np.testing.assert_array_equal(hits, c + f)
    np.testing.assert_array_equal(hits, n(old) + rescued - harmed)
    loss = np.square(np.maximum(2 - s * (2 * y.astype(float) - 1), 0)).mean(-1)
    row = hits[2]
    candidate = bool(
        row[1] >= row[0] + 2
        and c[2, 1] >= c[2, 0]
        and f[2, 1] >= f[2, 0]
        and row[1] > row[2]
        and loss[2, 1] <= loss[2, 0]
    )
    return {
        "trainingOnly": True,
        "paths": list(PATHS),
        "modes": list(MODES),
        "base": int(n(old)),
        "hits": hits.tolist(),
        "conflict": c.tolist(),
        "invariant": f.tolist(),
        "conflictBoth": n(both[..., conflict]).tolist(),
        "invariantBoth": n(both[..., ~conflict]).tolist(),
        "rescued": rescued.tolist(),
        "harmed": harmed.tolist(),
        "clipped": n(arrays["scale"] < 1).tolist(),
        "hinge": loss.tolist(),
        "screen": candidate,
        "aboveBase": bool(row[1] > n(old)),
        "aboveAllDirect": bool(row[1] > hits[:2].max()),
    }


def run(command, folder, digest, seal):
    raw, y, _ = inputs(folder, digest)
    group = np.repeat(design(TRAIN)[1].ravel() // 4, 2)
    path = folder / "cross.json"
    meta = {
        "registration": REG,
        "training": digest,
        "paths": list(PATHS),
        "modes": list(MODES),
        "folds": 8,
    }
    if command == "freeze":
        io.save(path, meta, predict(raw, y, group))
        return
    arrays = io.load(path, seal)
    if any(json.loads(path.read_text()).get(k) != v for k, v in meta.items()):
        raise ValueError("Unexpected study or source")
    score = evaluate(raw["base"], y, arrays)
    if command == "score":
        return score
    from rtm_repair_memodaydory_crosscheck import check

    if json.loads((folder / "cross-scores.json").read_text()) != score:
        raise ValueError("Changed scorecard")
    verified = check(raw, y, group, arrays)
    if not verified["reproduced"]:
        raise ValueError("Held predictions disagree")
    for i, m in np.ndindex(3, 3):
        correct = (arrays["scores"][i, m] > 0) == y
        by_pair = [0, 0]
        for j in range(0, len(y), 2):
            by_pair[int(y[j] == y[j + 1])] += int(correct[j] and correct[j + 1])
        if by_pair != [score[key][i][m] for key in ("conflictBoth", "invariantBoth")]:
            raise ValueError("Incorrect pair accounting")
    return dict(verified, seal=seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "score", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("digest")
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    result = run(a.command, a.folder, a.digest, a.seal)
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
