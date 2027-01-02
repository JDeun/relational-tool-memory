"""Post-seal replay of paired Dory margins under uncertainty about old evidence."""

import numpy as np
import rtm_repair_memodaycopyplan_data as plan
from rtm_repair_memodaycopyplan_replay import replay

eq = np.testing.assert_array_equal


def _verify_predictions(bank, raw, seal):
    """Check the evidence trace and every signed decision before using labels."""
    replay(bank, plan.read(9668), 976101)
    n = len(bank["old"])
    scores, pred = raw["scores"], seal["pred"]
    if (
        n != 512
        or scores.shape != (7, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or pred.shape != (7, 7, n, 3, 2, 4, 2, 32)
        or pred.dtype != np.bool_
        or seal["index"].dtype.kind not in "iu"
    ):
        raise ValueError("Invalid paired experiment layout")
    index = np.arange(32)
    np.random.default_rng(976104).shuffle(index)
    eq(seal["index"], index)
    if "order" in raw:
        order = np.tile(np.arange(7), (8, 1))
        rng = np.random.default_rng(976002)
        for row in order:
            rng.shuffle(row)
        eq(raw["order"], order)
    margins = scores.reshape(7, 32, 2)[:, index].astype(float)
    p = bank["prob"][..., 0, :]
    eq(p.shape, (n, 3, 2, 4, 32))
    eq(p[..., :2, :], p[..., 2:, :])
    reverse = p > 0.5
    for orientation in (0, 1):
        prior = (bank["old"] < 0) ^ bool(orientation)
        for a, pair in enumerate(margins):
            u = pair[np.arange(32), prior.astype(int)][:, None, None, None]
            v = pair[np.arange(32), (~prior).astype(int)][:, None, None, None]
            chosen = np.where(reverse, v, u)
            other = np.where(reverse, u, v)
            # Expand the linear combinations in endpoint coordinates. All
            # comparisons are strict to keep exact zero in the No class.
            references = (
                np.broadcast_to(u > 0, p.shape),
                np.broadcast_to(u > -v, p.shape),
                chosen > 0,
                (1 - p) * u > -p * v,
                3 * chosen > other,
                (1.5 - 2 * p) * u > (0.5 - 2 * p) * v,
                (1 - p) * np.tanh(u / 2) > -p * np.tanh(v / 2),
            )
            for r, ref in enumerate(references):
                eq(pred[r, a, ..., orientation, :], ref)
    eq(pred[..., :2, :, :], pred[..., 2:, :, :])
    eq(pred[1, ..., 0, :], pred[1, ..., 1, :])
    return index


def _targets(bank, index):
    """Post-seal reconstruction only. A/B remapping acts on truth and prior together."""
    rng = np.random.default_rng(976001)
    constant = np.arange(8) // 4
    rng.shuffle(constant)
    flip = rng.integers(2, size=(8, 2))
    layout = np.arange(32)
    rng.shuffle(layout)
    context = layout[index] // 4
    invariant = layout[index] // 2 % 2 == 1
    eq(invariant.sum(), 16)
    orient = np.array([False, True])[:, None]
    actual = (bank["truth"][:, :, None, :] < 0) ^ orient
    old = (bank["old"][:, None, None, :] < 0) ^ orient
    changed = bank["truth"] != bank["old"][:, None, :]
    eq(actual ^ old, np.broadcast_to(changed[:, :, None, :], actual.shape))
    selected = old[:, None, :, None] ^ (bank["prob"][..., 0, None, :] > 0.5)
    source_hits = (selected == actual[:, None, :, None]).sum(-1).mean((0, 2))
    eq(source_hits[..., 0], source_hits[..., 1])
    eq(source_hits[:, :2], source_hits[:, 2:])
    labels = np.where(invariant, constant[context] == 0, actual == flip[context, 0])
    eq(labels[:, :, 0] == labels[:, :, 1], np.broadcast_to(invariant, changed.shape))
    return labels, invariant, layout[index] % 2 == 1, source_hits[..., 0]


def _intervals(gap):
    n = gap.shape[1]
    rng = np.random.default_rng(976105)
    weights = np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(4096)]
    )
    draws = weights.astype(float) @ gap.transpose(1, 0, 2).reshape(n, -1)
    draws = draws.reshape(4096, 8, 3) / n

    def interval(values):
        return np.moveaxis(np.percentile(values, [2.5, 97.5], axis=0), 0, -1)

    return interval(draws), interval(draws[:, 2:].min(1))


def _outcomes(pred, labels, invariant, korean):
    target = labels[:, None, :, None]
    by_type = np.empty((7, 7, 3, 4, 2))
    language = np.empty_like(by_type)
    masks = (~invariant, invariant)
    for r, a in np.ndindex(7, 7):
        correct = pred[r, a] == target
        for k, mask in enumerate(masks):
            by_type[r, a, ..., k] = correct[..., mask].sum(-1).mean((0, 2, 4))
        for k, mask in enumerate((~korean, korean)):
            language[r, a, ..., k] = correct[..., mask].sum(-1).mean((0, 2, 4))
    eq(language.sum(-1), by_type.sum(-1))
    eq(by_type[:, :, :, :2], by_type[:, :, :, 2:])
    main = pred[5, 6, ..., 1, :, :] == labels[:, None]
    comparisons = [(4, 6), (2, 6), *((5, a) for a in range(6))]
    gap = np.empty((8, len(labels), 3))
    rescued, harmed = np.empty((2, 8, 3, 2))
    for j, (r, a) in enumerate(comparisons):
        other = pred[r, a, ..., 1, :, :] == labels[:, None]
        for out, event in ((rescued, main & ~other), (harmed, other & ~main)):
            for k, mask in enumerate(masks):
                out[j, :, k] = event[..., mask].sum(-1).mean((0, 2, 3))
        gap[j] = (main.sum(-1) - other.sum(-1)).mean((2, 3))
        eq(rescued[j] - harmed[j], by_type[5, 6, :, 1] - by_type[r, a, :, 1])
    delta = gap.mean(1)
    eq(delta, (rescued - harmed).sum(-1))
    ci, minimum = _intervals(gap)
    passed = np.array(
        [
            d[1] > 0
            and bounds[1, 0] > 0
            and d.min() >= 0
            and change[:, 1].min() >= -0.25
            for d, bounds, change in zip(delta, ci, rescued - harmed, strict=True)
        ]
    )
    return {
        "mean": by_type.sum(-1),
        "byType": by_type,
        "language": language,
        "delta": delta,
        "ci": ci,
        "minCI": minimum,
        "typeDelta": rescued - harmed,
        "rescued": rescued,
        "harmed": harmed,
        "passed": passed,
        "improved": passed[:2].all(),
        "internal": passed.all(),
    }


def check(bank, raw, seal, score):
    """Verify the stored predictions and paired uncertainty on the frozen panel."""
    index = _verify_predictions(bank, raw, seal)
    labels, invariant, korean, source = _targets(bank, index)
    expected = _outcomes(seal["pred"], labels, invariant, korean)
    for k, v in expected.items():
        if k in ("ci", "minCI"):
            np.testing.assert_allclose(score[k], v, atol=1e-12, rtol=0, equal_nan=False)
        else:
            eq(score[k], v)
    passed = expected["passed"]
    return {
        "reproduced": True,
        "restored": True,
        "sourceHits": source.tolist(),
        "passed": passed.tolist(),
        "improved": bool(expected["improved"]),
        "beatsSix": bool(passed[2:].all()),
        "internal": bool(expected["internal"]),
        "minCI": expected["minCI"].tolist(),
    }
