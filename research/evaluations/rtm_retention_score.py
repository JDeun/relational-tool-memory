"""R949–964. Block- and family-stratified inference for a preregistered paired test."""

import numpy as np


def describe(gain, mask, indices):
    # Count a shared pre-change step once. Overall performance averages both worlds.
    count = mask.sum(-2)
    weight = count > 0
    paired = np.where(mask, gain, 0).sum(-2) / np.maximum(count, 1)
    n, total = weight.sum(-1), paired.sum(-1)
    assert n.shape == (2, 4, 8) and (n > 0).all()
    draws = total[indices].sum((1, 2, 3)) / n[indices].sum((1, 2, 3))
    return {
        "pairs": int(n.sum()),
        "gain": float(total.sum() / n.sum()),
        "families": (total.sum((0, 2)) / n.sum((0, 2))).tolist(),
        "blocks": (total.sum((1, 2)) / n.sum((1, 2))).tolist(),
        "bounds": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def contrasts(gain, phase, indices):
    names = ["before", "rule", "fault", "ruleReturn", "faultReturn"]
    info = {k: describe(gain, phase == i, indices) for i, k in enumerate(names)}
    info["all"] = describe(gain, np.ones_like(phase, bool), indices)
    # Within each pair the roles may be reversed. Align them before differencing.
    changed = (phase == 1) | (phase == 2)
    np.testing.assert_array_equal((phase == 1).sum(-2), (phase == 2).sum(-2))
    signed = np.where(phase == 2, gain, -gain)
    info["difference"] = describe(2 * signed, changed, indices)
    return info


def uniform(record):
    return record["bounds"][0] > 0 and min(*record["blocks"], *record["families"]) > 0


def gates(group):
    retention = group["applyVsIgnore"]
    controller = group["softVsApply"]
    return {
        "retention": uniform(retention["difference"])
        and all(retention[k]["bounds"][0] > 0 for k in ("ruleReturn", "faultReturn")),
        "controller": uniform(controller["all"])
        and uniform(group["softVsIgnore"]["all"])
        and controller["rule"]["bounds"][0] > 0
        and all(
            controller[k]["gain"] >= 0 for k in ("fault", "ruleReturn", "faultReturn")
        ),
    }


def timing_controls(x):
    off, on, q = (x[..., i, :] for i in range(3))
    lag = np.zeros_like(q)
    lag[..., 1:] = q[..., :-1]
    return np.stack([on + alpha * (off - on) for alpha in (7 / 64, lag)], axis=-2)


def timing(x, y, phase, indices):
    off, on, _, soft, _ = np.moveaxis(x, -2, 0)
    delta = on - off
    denom = (delta**2).sum()
    oracle = float(np.clip(((on - y) * delta).sum() / denom, 0, 1)) if denom else 0.0
    best = on - oracle * delta
    controls = timing_controls(x)
    info = {
        name: contrasts(
            (controls[..., i, :] - y) ** 2 - (soft - y) ** 2, phase, indices
        )
        for i, name in enumerate(("softVsConstant", "softVsLag"))
    }
    passed = all(uniform(c["all"]) for c in info.values())
    return info | {
        "pass": passed,
        "postHocDiscount": oracle,
        "postHocGainVsApply": float(((on - y) ** 2 - (best - y) ** 2).mean()),
        "softVsPostHoc": float(((best - y) ** 2 - (soft - y) ** 2).mean()),
    }


def evaluate(entries, versions, y, phase):
    def pair(x):
        x = np.asarray(x)
        assert x.shape[:2] == (16, 16)
        return x.reshape(2, 2, 4, 16, *x.shape[2:]).transpose(
            0, 2, 3, 1, *range(4, x.ndim + 2)
        )

    items = [entries[str(v)] for v in versions]
    flags = pair([i["matched"] for i in items])
    assert flags.dtype == bool and (flags.sum(2) == 8).all()
    np.testing.assert_array_equal(flags[..., 0], flags[..., 1])
    probs = pair([[cell["p"] for cell in i["cells"]] for i in items])
    actual, types = pair(y), pair(phase)
    assert actual.shape == types.shape == (2, 4, 16, 2, 64)
    assert np.isin(actual, [0, 1]).all()
    np.testing.assert_array_equal(
        types[..., 1, :], np.array([0, 2, 1, 4, 3])[types[..., 0, :]]
    )
    diff = actual[..., 0, :] != actual[..., 1, :]
    assert np.isin(types[..., 0, :][diff], [1, 2]).all()
    losses = (probs - actual[..., None, :]) ** 2
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    results = {}
    for name, flag in (("matched", True), ("unmatched", False)):
        m = flags[..., 0] == flag
        subset = losses[m].reshape(2, 4, 8, 2, 5, 64)
        t = types[m].reshape(2, 4, 8, 2, 64)
        results[name] = {
            label: contrasts(
                subset[..., ctrl, :] - subset[..., candidate, :], t, indices
            )
            for label, ctrl, candidate in (
                ("applyVsIgnore", 0, 1),
                ("softVsApply", 1, 3),
                ("softVsIgnore", 0, 3),
                ("hardVsApply", 1, 4),
                ("hardVsIgnore", 0, 4),
            )
        }
        x = probs[m].reshape(2, 4, 8, 2, 5, 64)
        if flag:
            comparison = timing(x, actual[m].reshape(2, 4, 8, 2, 64), t, indices)
        q = x[..., 2, :]
        results[name]["changeProbability"] = [
            {
                "mean": float(q[t == j].mean()),
                "hardIgnore": int((q[t == j] > 0.5).sum()),
                "count": int((t == j).sum()),
            }
            for j in range(5)
        ]
    return {
        "timing965": comparison,
        "divergentPairs": int(diff.sum()),
        "results": results,
        "pass": gates(results["matched"]),
    }
