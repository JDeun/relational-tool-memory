"""R8784. Check ridge optimality, candidate decisions and transfer criteria."""

import numpy as np
import rtm_repair_memodayonestate_data as data
from rtm_repair_memodaytransfer_service import labels

eq = np.testing.assert_array_equal


def _check(array, shape, name, *, codes=None):
    eq(array.shape, shape, err_msg=name)
    if codes is not None:
        if array.dtype.kind not in "iu" or (array < 0).any() or (array >= codes).any():
            raise ValueError(f"Invalid codes for {name}")
    elif array.dtype.kind != "f" or not np.isfinite(array).all():
        raise ValueError(f"Invalid floating values for {name}")


def _unit(values, mean):
    centered = values.astype(np.float64) - mean
    norm = np.sqrt(np.einsum("...j,...j->...", centered, centered))
    # A state at the exact training mean contributes a zero feature row.
    return centered / np.where(norm == 0, 1.0, norm)[..., None]


def _equation(a, b, y, mean, weights):
    """Test X.T(XW-Y)+0.01W=0 without building a Gram matrix or solving."""
    first = a.reshape(-1, a.shape[-1])
    second = b.reshape(-1, b.shape[-1])
    center = (first.sum(0, dtype=np.float64) + second.sum(0, dtype=np.float64)) / (
        2 * len(first)
    )
    np.testing.assert_allclose(mean, center, rtol=1e-11, atol=1e-12)
    left, right = _unit(first, mean), _unit(second, mean)
    # The second instruction reverses every digit label. With memory off,
    # two identical state matrices have zero signal exactly.
    signal = (left - right).T @ y
    fitted = left.T @ (left @ weights) + right.T @ (right @ weights)
    residual = fitted + 0.01 * weights - signal
    relative = np.max(np.abs(residual)) / max(1.0, np.max(np.abs(signal)))
    if not np.isfinite(relative) or relative > 1e-8:
        raise ValueError(f"Ridge normal equations violated by {relative}")
    return relative


def _pick(logits, offers):
    """Read a score vector per order with the lower ID winning exact ties."""
    low, high = np.sort(offers, axis=-1).transpose(2, 0, 1)
    p, j = np.indices(low.shape)
    return np.where(logits[p, j, high] > logits[p, j, low], high, low)


def replay(raw, train, future, means, weights):
    """Independently decode one backbone without its observed source choices."""
    _check(train, (64, 16, 2), "train", codes=8)
    _check(future, (64, 4, 2), "future", codes=8)
    for offers in (train, future):
        if np.any(offers[..., 0] == offers[..., 1]):
            raise ValueError("Repeated number in an offer")
    d = raw["trainHidden"].shape[-1]
    _check(raw["trainHidden"], (64, 5, 16, d), "trainHidden")
    _check(raw["hidden"], (64, 7, 4, d), "hidden")
    _check(raw["scores"], (64, 7, 4, 8), "scores")
    _check(means, (3, d), "means")
    _check(weights, (3, d, 8), "weights")
    if weights.dtype != np.float64 or means.dtype != np.float64:
        raise ValueError("Expected double-precision ridge parameters")
    eq(weights[0], 0, err_msg="off solution")
    y = np.zeros((64 * 16, 8))
    y[np.arange(len(y)), train[..., 0].ravel()] = 1
    y[np.arange(len(y)), train[..., 1].ravel()] = -1
    residuals = []
    for k, (i, j) in enumerate(((0, 0), (1, 2), (3, 4))):
        residuals.append(
            _equation(
                raw["trainHidden"][:, i],
                raw["trainHidden"][:, j],
                y,
                means[k],
                weights[k],
            )
        )
    pred = np.empty((64, 7, 4), dtype=np.int64)
    native = np.empty_like(pred)
    scores = raw["scores"].astype(np.float64)
    for arm, k in enumerate((0, 1, 1, 2, 2, 1, 1)):
        values = _unit(raw["hidden"][:, arm], means[k])
        pred[:, arm] = _pick(values @ weights[k], future)
        native[:, arm] = _pick(scores[:, arm], future)
    contrast = np.empty((64, 2, 2, 4), dtype=np.int64)
    for k, arm in enumerate((1, 3)):
        margin = scores[:, arm] - scores[:, arm + 1]
        contrast[:, k, 0] = _pick(margin, future)
        contrast[:, k, 1] = _pick(-margin, future)
    return pred, native, contrast, np.asarray(residuals)


def _gate(instructed, joint, hits, arithmetic, damaged, restored):
    # Thresholds on integer counts avoid rounding a near miss into a pass.
    return (
        (joint[1] - joint[4]) * 100 >= 5 * 256
        and min(instructed[1]) * 100 >= 90 * 256
        and joint[1] * 100 >= 80 * 256
        and (joint[2] - joint[1]) * 100 <= 2 * 256
        and hits[1] >= hits[4]
        and damaged == restored == 256
        and (arithmetic[0] - arithmetic[1]) * 100 <= 2 * 64
    )


def outcomes(pred, native, contrast, future, choice, target, math_scores, arithmetic):
    _check(choice, (64,), "choice", codes=2)
    _check(target, (64, 4), "target", codes=8)
    _check(math_scores, (64, 7, 8), "mathScores")
    _check(arithmetic, (64,), "arithmetic", codes=8)
    p = np.arange(64)
    eq(arithmetic, (5 * (p % 8) + p // 8) % 8)
    hits = np.zeros(9, dtype=np.int64)
    instructed = np.zeros((8, 2), dtype=np.int64)
    by_group = np.zeros((8, 4), dtype=np.int64)
    for method in range(8):
        for i, bit in enumerate(choice):
            if method >= 6:
                pair = contrast[i, method - 6]
            else:
                scores = pred if method < 3 else native
                a, b = ((0, 0), (1, 2), (3, 4))[method % 3]
                pair = scores[i, [a, b]]
            adheres = pair == future[i].T
            instructed[method] += adheres.sum(1)
            by_group[method, i // 16] += np.count_nonzero(adheres.all(0))
            hits[method] += np.count_nonzero(pair[bit] == target[i])
    hits[8] = np.count_nonzero(future[p, :, choice] == target)
    joint = by_group.sum(1)
    counts = np.array(
        [
            np.count_nonzero(math_scores[p, arm].argmax(-1) == arithmetic)
            for arm in (0, 1 + choice, 3 + choice)
        ]
    )
    damaged = np.count_nonzero(pred[:, 5] == pred[p, 2 - choice])
    restored = np.count_nonzero(pred[:, 6] == pred[p, 1 + choice])
    return {
        "hits": hits,
        "instructed": instructed,
        "joint": joint,
        "byGroup": by_group,
        "arithmeticHits": counts,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "passed": _gate(instructed, joint, hits, counts, damaged, restored),
        # No isolated timings were taken for the one-state reader.
        "directWin": False,
    }


def _evidence(obs, ep):
    first = obs["histories"][:, :, 2] == obs["histories"][:, :, 1]
    priority = (first[:, 0] != first[:, 1]) | (obs["changed"] == 1)
    tie = np.random.default_rng(877803)
    called = np.zeros(64, dtype=bool)
    for start in range(0, 64, 8):
        order = start + tie.permutation(8)
        called[sorted(order, key=lambda j: not priority[j])[:3]] = True
    eq(obs["calls"], called)
    eq(obs["probe"][~called], -1)
    chosen = first[:, 0].copy()
    chosen[called] = obs["probe"][called, 1] == obs["probe"][called, 2]
    eq(obs["choice"], chosen)
    eq(ep["choice"], chosen)


def report():
    obs, ep, lock, score = map(data.read, (8778, 8779, 8782, 8783))
    _evidence(obs, ep)
    actual = labels(877802)
    eq(score["target"], actual["target"])
    eq(score["correctSources"], np.count_nonzero(ep["choice"] == actual["source"]))
    eq(actual["target"], obs["future"][np.arange(64), :, actual["source"]])
    residuals, rows = [], []
    for i in range(2):
        raw = data.read(8780 + i)
        pred, native, contrast, err = replay(
            raw, obs["train"], obs["future"], lock[f"means{i}"], lock[f"weights{i}"]
        )
        residuals.append(err)
        for k, values in (("pred", pred), ("native", native), ("contrast", contrast)):
            eq(lock[k][i], values, strict=True, err_msg=k)
        rows.append(
            outcomes(
                pred,
                native,
                contrast,
                obs["future"],
                ep["choice"],
                actual["target"],
                raw["mathScores"],
                raw["arithmetic"],
            )
        )
    for key in rows[0]:
        eq(score[key], np.stack([r[key] for r in rows]), err_msg=key)
    return {
        "run": 8784,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8778, 8784)],
        "layout": "Independent matrix-free ridge residuals and replay of decisions, joint adherence, source, repair and arithmetic tests.",
    }, {
        "residual": np.stack(residuals),
        "reproduced": np.ones(2, dtype=bool),
        "passed": score["passed"],
        "directWin": score["directWin"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8784, "verify"), *report())
