"""R9171. Independently replay one map per history and audit paired intervals."""

import numpy as np

eq = np.testing.assert_array_equal


def _probabilities(obs, table, plan, i):
    """Reconstruct map i of history i from the actual replies in all four regimes."""
    order = obs["order"][i]
    eq(np.sort(order), np.arange(32))
    rank = np.argsort(order)
    actual = obs["change"][i, :, i]
    address, reply, stage = np.moveaxis(obs["log"][i, :, i], -1, 0)
    eq(stage, np.tile([1, 1, 1, 2, 2, 2, 3, 3], (4, 1)))
    eq(reply, np.take_along_axis(actual, address, axis=1))
    code = reply.astype(int) @ (1 << np.arange(7, -1, -1))
    eq(code, obs["code"][i, :, i])
    eq(table["bits"][code], reply)
    eq(address, order[table["ranks"][code]])

    site, bit = np.moveaxis(obs["extra"][i, :, i], -1, 0)
    if np.any((site < 0) | (site >= 32)) or np.any(
        site[..., None] == address[:, None, :]
    ):
        raise ValueError("Invalid ninth probe")
    eq(bit, np.take_along_axis(actual, site, axis=1))
    before = table["posterior"][code]
    after = plan["after"][code[:, None], rank[site], bit.astype(int)]
    # The probability tables are in recovered rank order. Reports, true
    # changes, and demand weights are all indexed by physical site ID.
    p = np.concatenate((before[:, None], after), axis=1)[..., rank]
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid posterior")
    eq(np.round(p, 12) > 0.5, obs["decision"][i, :, i])
    return p


def _sample(p, change, weight, levels, bins, panel, erased, plain, truth):
    """Count the two tenants separately without assuming opposite answers."""
    # At an exact halfway point, select the lower of the two confidence
    # levels. Convert back to the original R8934 ordering for panel lookup.
    order = np.argsort(levels)
    cut = (levels[order[:-1]] + levels[order[1:]]) / 2
    closest = order[np.searchsorted(cut, np.maximum(p, 1 - p), side="left")]
    eq(bins, closest)
    slots = np.arange(64)
    site = slots // 2
    confidence = closest[..., site]
    flip = np.round(p[..., site], 12) > 0.5
    actual = change[:, site].astype(int)
    probability = p[..., site, None]
    agree = truth[..., 0] == truth[..., 1]
    eq(agree.sum(axis=1), np.full(64, 2))
    groups = np.stack((agree, ~agree), axis=-1)
    demand = groups * weight[site, None, None].astype(float) / 2
    result = np.zeros((4, 5, 2, 6, 2))
    for old in (0, 1):
        target = np.where((actual ^ old)[..., None], truth[..., 1], truth[..., 0])
        source = flip.astype(int) ^ old
        for model in range(2):
            measured = panel[model]
            readers = [measured[j, confidence, source, slots] for j in range(3)]
            fixed = measured[0, order[-1], source, slots]
            off = np.broadcast_to(erased[model], fixed.shape)
            # This control uses the raw change probability for a transition
            # away from the old source, without binning or decision rounding.
            original = plain[model, ..., old].astype(float)
            other = plain[model, ..., 1 - old].astype(float)
            direct = (1 - probability) * original + probability * other
            actions = np.stack((*readers, fixed, off, direct > 0), axis=2)
            correct = actions == target[:, None, None]
            result[:, :, model] += np.tensordot(correct, demand, axes=2)
    return result


def _summary(score):
    hits = score["hits"]
    if hits.shape != (64, 4, 5, 2, 6, 2) or not np.all((hits >= 0) & (hits <= 256)):
        raise ValueError("Invalid map-averaged group counts")
    # Every group total on a map is a half-integer. Each stored mean covers
    # 64 maps, with the same demand weights in all five policy arms.
    eq(128 * hits, np.round(128 * hits))
    totals = hits[:, :3].sum(axis=-1).mean(axis=1)
    current = totals[:, 2, :, 0]
    controls = np.stack(
        (
            totals[:, 1, :, 0],
            totals[:, 2, :, 3],
            totals[:, 2, :, 1],
            totals[:, 2, :, 2],
            totals[:, 2, :, 4],
            totals[:, 2, :, 5],
            totals[:, 0, :, 0],
        ),
        axis=-1,
    )
    diff = current[..., None] - controls
    draws = np.random.default_rng(917005).integers(64, size=(4096, 64))
    counts = np.bincount(
        (draws + 64 * np.arange(4096)[:, None]).ravel(), minlength=4096 * 64
    ).reshape(4096, 64)
    values = np.sort(counts @ diff.reshape(64, -1) / 64, axis=0)
    # Exact positions for linear interpolation at 1/40 and 39/40.
    limits = []
    for fraction in (1, 39):
        j, r = divmod(fraction * (len(values) - 1), 40)
        limits.append(((40 - r) * values[j] + r * values[j + 1]) / 40)
    bounds = np.stack(limits, axis=-1).reshape(2, 7, 2)
    point = diff.mean(axis=0)
    primary = hits[:, :3].mean(axis=(0, 1))
    agreeing = primary[2, :, :, 0]
    gap = agreeing[:, :1] - agreeing[:, [1, 2, 4, 5]]
    for key, expected in (
        ("point", point),
        ("ci", bounds),
        ("primary", primary),
        ("twoExceptions", hits[:, 3].mean(axis=0)),
        ("agreeGap", gap),
    ):
        np.testing.assert_allclose(score[key], expected, atol=1e-10, rtol=0)
    passes = np.zeros((2, 3), dtype=bool)
    for model in (0, 1):
        for comparison in (0, 1):
            passes[model, comparison] = (
                point[model, comparison] >= 1 and bounds[model, comparison, 0] > 0
            )
        passes[model, 2] = all(
            point[model, j] >= 4 and bounds[model, j, 0] > 0 and gap[model, j - 2] >= -1
            for j in range(2, 6)
        )
    eq(score["passed"], passes)


def check(obs, table, plan, impact, panel, erased, truth, study, score):
    levels = impact["weights"]
    plain = impact["plain"]
    eq(study["levels"], levels)
    if (
        levels.shape != (3,)
        or np.unique(levels).size != 3
        or not np.all((levels > 0.5) & (levels <= 1))
        or study["bins"].shape != (64, 4, 64, 5, 32)
        or study["bins"].dtype.kind not in "iu"
        or not np.isin(study["bins"], [0, 1, 2]).all()
        or plain.shape != (2, 64, 4, 2)
        or not np.isfinite(plain).all()
        or score["sample"].shape != (64, 4, 5, 2, 6, 2)
    ):
        raise ValueError("Invalid confidence levels, branches or audit sample")
    for x, shape in (
        (panel, (2, 3, 3, 2, 64, 4)),
        (erased, (2, 64, 4)),
        (truth, (64, 4, 2)),
        (obs["change"], (64, 4, 64, 32)),
    ):
        if x.shape != shape or not np.isin(x, (0, 1)).all():
            raise ValueError("Expected binary reports and change maps")
    for i in range(64):
        weight = obs["weight"][i, 0]
        eq(np.sort(weight), np.repeat([1, 9], [28, 4]))
        p = _probabilities(obs, table, plan, i)
        sample = _sample(
            p,
            obs["change"][i, :, i],
            weight,
            levels,
            study["bins"][i, :, i],
            panel,
            erased,
            plain,
            truth,
        )
        eq(score["sample"][i], sample)
    _summary(score)
    return {"reproduced": np.array(True)}


def report():
    import rtm_repair_memodaycrossdemand_data as d

    return {
        "run": 9171,
        "registration": d.REG,
        "sources": [
            d.PINS[n] for n in (8927, 8931, 8934, 8938, 9128, 9134, 9163, 9169, 9170)
        ],
        "layout": (
            "Rebuilt map i from history i under all conditions and both prior "
            "sources. Verified confidence assignments, six readers and group "
            "counts on these maps. Paired estimates and intervals use the "
            "stored 64-map means for all histories."
        ),
    }, check(
        d.demand.read(9163),
        d.ninth.table.read(9128),
        d.ninth.read(9134),
        d.impact.read(8934),
        d.impact.read(8938)["pred"],
        d.anchor.read(8931)["pred"][:, 5],
        d.anchor.layout()[0],
        d.read(9169),
        d.read(9170),
    )


if __name__ == "__main__":
    import rtm_repair_memodaycrossdemand_data as d

    d.io.save(d.file(9171, "verify"), *report())
