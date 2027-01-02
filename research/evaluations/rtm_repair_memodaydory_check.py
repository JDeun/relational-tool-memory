"""R9757. Reconstruct Dory evidence, decisions, ridge fits and timing gates."""

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_verify import observe

eq = np.testing.assert_array_equal


def _near(a, b, atol=1e-10, rtol=0):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol, equal_nan=False)


def _targets(index, seed):
    full = edges(seed)
    eq(index, full[:32])
    return _labels(full, seed)[:32].reshape(8, 16, 2)


def routing(bank, routes, seal, raw):
    observe(bank, seal, routes, 975001)
    old = bank["old"][:, None, None, None, :] < 0
    past = np.broadcast_to(old, routes["indices"].shape)
    side = past ^ (bank["prob"][..., 0, :] > 0.5)
    for k, value in (("side", side), ("past", past)):
        eq(value[..., :2, :], value[..., 2:, :])
        for source in (routes, seal):
            eq(source[k], value.astype(np.uint8), strict=True)
    grid = seal["grid"]
    if (
        grid.shape != (2, 9, 8, 16, 2)
        or grid.dtype != np.float32
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Invalid sealed margins")
    eq(raw["grid"], grid, strict=True)
    eq(grid[:, 5], grid[:, 0, ..., ::-1])
    eq(grid[:, 6], grid[:, 0])
    eq(grid[:, 8], grid[:, 1])
    return side, past


def ridge(train, y):
    """Check the primal normal equations, projected gradient space and MSE."""
    specs = (
        ("rtm", "x", "pre"),
        ("post", "x", "late"),
        ("directX", "x", None),
        ("directZ", "z", None),
    )
    for key, size in (("x", 6145), ("z", 6145), ("pre", 3072), ("late", 3072)):
        eq(train[key].shape, (2, 256, size))
        if not np.isfinite(train[key]).all():
            raise ValueError("Nonfinite training state")
    eq(train["base"].shape, (2, 256))
    stationarity = np.empty((2, 4))
    errors = np.empty_like(stationarity)
    for i, j in np.ndindex(2, 4):
        arm, feature, grad = specs[j]
        x = train[feature][i].astype(float)
        w, v = [train[arm + k][i].astype(float) for k in ("W", "V")]
        eq(x[:, -1], 1)
        if grad:
            eq(v.shape, (4, 3072))
            _near(v @ v.T, np.eye(4), atol=1e-5)
            jac = train[grad][i].astype(float)
            g = jac @ v.T
            top = np.linalg.eigvalsh(jac @ jac.T)[-4:]
            _near(np.linalg.eigvalsh(g.T @ g), top, rtol=1e-5, atol=1e-10)
        else:
            eq(v, np.ones((1, 1)))
            g = np.ones((256, 1))
        eq(w.shape, (6145, g.shape[1]))
        target = (4 * y - 2 - train["base"][i]).astype(float)
        residual = ((x @ w) * g).sum(-1) - target
        reg = 0.1 * np.square(g).sum() / len(g)
        normal = x.T @ (residual[:, None] * g) + reg * w
        scale = np.linalg.norm(x.T @ (target[:, None] * g))
        stationarity[i, j] = np.linalg.norm(normal) / max(scale, 1e-12)
        mse = np.square(residual).mean()
        saved = train[arm + "MSE"][i]
        errors[i, j] = abs(saved - mse)
        _near(mse, saved, atol=1e-5, rtol=1e-5)
    _near(stationarity, 0, atol=1e-5)
    return stationarity, errors


def _frequencies(source, truth):
    # Count worlds by (context, true side, chosen side). The same truth
    # applies to the clean, stale, repaired and rolled-back observations.
    code = 4 * (np.arange(32) % 8) + 2 * (truth[:, None, :, None, :] < 0) + source
    eq(code[..., :2, :], code[..., 2:, :])
    frequency = np.empty((3, 4, 32), float)
    for r, p in np.ndindex(3, 4):
        frequency[r, p] = np.bincount(code[:, r, :, p].ravel(), minlength=32) / (
            2 * len(truth)
        )
    return code[..., 1, :], frequency


def _intervals(context):
    rng = np.random.default_rng(946101)

    def weights(n):
        ids = rng.integers(n, size=(4096, n))
        return np.array([np.bincount(row, minlength=n) for row in ids], float)

    n = context.shape[-2]
    histories, cases = weights(n), weights(8)
    ci = np.empty((*context.shape[:3], 2))
    for i, r, a in np.ndindex(context.shape[:3]):
        gap = context[i, r, 0] - context[i, r, a]
        samples = ((histories @ gap) * cases).sum(-1) / n
        ci[i, r, a] = np.percentile(samples, [2.5, 97.5])
    return ci


def answers(result, grid, side, past, truth, target):
    lookup = [_frequencies(source, truth) for source in (side, past)]
    context = np.empty((2, 3, 9, len(truth), 8))
    phase = np.empty((2, 3, 9, 4))
    groups = np.empty((2, 3, 9, 2))
    language = np.empty_like(groups)
    ctx, actual, selected = np.unravel_index(np.arange(32), (8, 2, 2))
    varying = target[ctx, :, 0] != target[ctx, :, 1]
    korean = np.arange(16) // 4 % 2 == 1
    for i, a in np.ndindex(2, 9):
        stale, counts = lookup[int(a == 6)]
        matches = (grid[i, a, ctx, :, selected] > 0) == target[ctx, :, actual]
        total = matches.sum(-1)
        phase[i, :, a] = counts @ total
        for out, mask in ((groups, varying), (language, korean)):
            out[i, :, a] = counts[:, 1] @ np.stack(
                [(matches & x).sum(-1) for x in (~mask, mask)], -1
            )
        hits = total[stale]
        context[i, :, a] = np.stack(
            [hits[..., j::8].sum(-1).mean(2).T for j in range(8)], axis=-1
        )
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    for k, v in (
        ("context", context),
        ("mean", mean),
        ("gain", gain),
        ("phase", phase),
        ("groups", groups),
        ("language", language),
    ):
        eq(result[k], v)
    eq(phase[..., :2], phase[..., 2:])
    eq(mean, phase[..., 1])
    eq(mean, groups.sum(-1))
    eq(mean, language.sum(-1))
    eq(result["restored"], True)
    ci = _intervals(context)
    _near(ci, result["ci"])
    internal = np.array(
        [
            all(
                gain[i, 0, a] >= 8 and ci[i, 0, a, 0] > 0 and min(gain[i, 1:, a]) >= -1
                for a in (1, 2, 3, 4)
            )
            for i in (0, 1)
        ]
    )
    eq(result["internal"], internal, strict=True)
    return mean, internal


def _p95(rows):
    times = np.sort(rows, axis=-1).astype(float)
    idx, r = divmod(19 * (times.shape[-1] - 1), 20)
    return ((20 - r) * times[..., idx] + r * times[..., idx + 1]) / 20_000_000


def costs(result, raw, mean, ns):
    rng = np.random.default_rng(975301)
    order = np.array([rng.permutation(5) for _ in range(64)], np.uint8).reshape(
        2, 32, 5
    )
    eq(raw["order"], order, strict=True)
    times, peak, base, reserved = [
        raw[k] for k in ("ns", "peak", "baseline", "reserved")
    ]
    eq(ns.shape, (512, 3, 2, 4, 3, 2))
    for x in (times, peak, base, reserved, ns):
        if (
            (x is not ns and x.shape != (2, 5, 32))
            or x.dtype.kind not in "iu"
            or np.any(x <= 0)
        ):
            raise ValueError("Invalid timing or memory capture")
    if (peak < base).any() or (reserved < peak).any():
        raise ValueError("Inconsistent GPU allocation")
    for key, value in (
        ("peakBytes", peak),
        ("baselineBytes", base),
        ("reservedBytes", reserved),
        ("extraBytes", peak - base),
    ):
        eq(result[key], value.max(-1))
    wall = times.sum(-1).astype(float) * 2 / 1e6
    hits = mean[:, 1, :5]
    per = np.divide(wall, hits, out=np.full_like(wall, np.inf), where=hits > 0)
    sql = ns[..., 0, :].transpose(1, 3, 4, 0, 2).reshape(3, 4, 2, -1)
    for key, value in (
        ("batchMs", wall / 64),
        ("p95Ms", _p95(times)),
        ("wallMs", wall),
        ("hits", hits),
        ("perHitMs", per),
        ("hitsPerSecond", hits * 1000 / wall),
        ("sqlMs", sql.mean(-1) / 1e6),
        ("sqlP95Ms", _p95(sql)),
    ):
        _near(result[key], value, atol=1e-12, rtol=1e-12)
    wins = np.array(
        [
            [
                np.isfinite(per[i, 0])
                and per[i, 0] <= per[i, j]
                and peak[i, 0].max() <= peak[i, j].max()
                for j in (2, 3)
            ]
            for i in (0, 1)
        ]
    )
    eq(result["wins"], wins, strict=True)
    eq(result["efficient"], wins.all(1), strict=True)
    return wins.all(1)


def report():
    panel, bank, routes, train, raw, seal, score, cost = map(m.read, range(9749, 9757))
    side, past = routing(bank, routes, seal, raw)
    expected = _targets(panel["train_index"], 974901).reshape(-1).astype(np.float32)
    eq(panel["y"], expected, strict=True)
    stationarity, errors = ridge(train, expected)
    target = _targets(panel["index"], 974902)
    mean, internal = answers(score, seal["grid"], side, past, bank["truth"], target)
    efficient = costs(cost, raw, mean, bank["ns"])
    return m.meta(
        9757,
        [9329, 9668, *range(9749, 9757)],
        "Independent verification of histories, routes, report sides, controls, primal ridge conditions, hits, two-axis intervals, wall time and GPU memory. Fit diagnostics by loop count and RTM, post, direct X, direct Z.",
    ), {
        "reproduced": np.asarray(True),
        "internal": internal,
        "efficient": efficient,
        "adopted": internal & efficient,
        "stationarity": stationarity,
        "fitErrors": errors,
    }


if __name__ == "__main__":
    m.io.save(m.file(9757, "check"), *report())
