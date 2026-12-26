"""R9266. Reconstruct the conflict kernels, five choices and stratified gains."""

import numpy as np
import rtm_repair_memodaypairselect_fit as d
from rtm_repair_memodaydemandcost_verify import _percentile

eq = np.testing.assert_array_equal
READERS = ("alone", "concat", "post")


def _units(raw):
    units = np.zeros((2, 2, 128, 1024), np.float64)
    for j, (a, b) in enumerate(((raw["h"][0], raw["h"][1]), (raw["a"], raw["b"]))):
        for lang in (0, 1):
            diff = np.subtract(a[lang::2], b[lang::2], dtype=np.float64).reshape(
                128, 1024
            )
            if not np.isfinite(diff).all():
                raise ValueError("Invalid paired feature")
            norm = np.sqrt(np.einsum("ij,ij->i", diff, diff))[:, None]
            np.divide(diff, norm, out=units[j, lang], where=norm > 0)
    return units


def _fit(train, labels, fit):
    if labels.shape != (64, 4, 2) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Bad training labels")
    units = _units(train)
    for key, size in (("unit", units.shape), ("alpha", units.shape[:-1])):
        a = fit[key]
        if a.shape != size or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid fitted {key}")
    np.testing.assert_allclose(
        fit["unit"], units, rtol=1e-12, atol=1e-14, equal_nan=False
    )
    conflict = labels[..., 0] != labels[..., 1]
    for reader, lang in np.ndindex(2, 2):
        target = np.where(conflict[lang::2].ravel(), 1, -1)
        eq(target.sum(), 0)
        x = units[reader, lang]
        alpha = fit["alpha"][reader, lang]
        # The squared Gram matrix is positive semidefinite. The ridge
        # makes these equations sufficient to check the unique solution.
        fitted = np.square(x @ x.T) @ alpha + 0.1 * alpha
        np.testing.assert_allclose(fitted, target, rtol=0, atol=1e-10, equal_nan=False)
    return units, fit["alpha"]


def _panel(panel, raw, ref, endpoints, truth, train, alpha):
    signs = ref["direction"]
    eq(raw["direction"], signs)
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    labels = panel.pairing()[1]
    selected = (signs[0] < 0).astype(int)
    eq(truth, labels[np.arange(64)[None, :, None], np.arange(4), selected[..., None]])
    test = _units(raw)
    score = np.empty((2, 64, 4))
    for j, lang in np.ndindex(2, 2):
        inner = np.einsum("id,jd->ij", test[j, lang], train[j, lang])
        score[j, lang::2] = (np.square(inner) @ alpha[j, lang]).reshape(32, 4)
    pred = np.empty((3, 3, 5, 2, 64, 4), bool)
    # Routing changes the institution that sees each endpoint. The
    # conflict kernel is symmetric and never sees the target or phase.
    flipped = signs[:, 0] != signs[0, 0]
    for i, name in enumerate(READERS):
        arm = panel.ARMS.index(name)
        values = endpoints[i]
        eq(values, ref["scores"][0, arm])
        for phase in range(3):
            y = np.where(flipped[phase, :, None], values[::-1], values)
            eq(y, ref["scores"][phase, arm])
            eq(y > 0, ref["pred"][phase, arm])
            common = y.mean(0) > 0
            high = np.where(y == y[::-1], common, y > y[::-1])
            pred[phase, i, 0] = np.where(score[0] > 0, high, common)
            pred[phase, i, 1] = np.where(score[1] > 0, high, common)
            pred[phase, i, 2] = y > 0
            pred[phase, i, 3] = common
            pred[phase, i, 4] = high
    eq(pred[0], pred[2])
    return score, pred


def _bounds(count, both):
    main = count[:, 0, 0]
    paired = both[:, 0].astype(np.int64)
    delta = np.stack(
        (
            paired[:, 0] - paired[:, 2],
            main - count[:, 0, 2],
            main - count[:, 1, 1],
            main - count[:, 2, 1],
        ),
        axis=-1,
    )
    sites = delta.reshape(3, 32, 8, 4).sum(2)
    draws = np.random.default_rng(926501).integers(32, size=(4096, 3, 32))
    # Resample only within each panel. Keep both languages, all pairs
    # and both institutions together, then average the three panel totals.
    sums = np.zeros((4096, 4), np.int64)
    for i, panel in enumerate(sites):
        freq = np.stack([np.bincount(row, minlength=32) for row in draws[:, i]])
        sums += freq @ panel
    ordered = np.sort(sums, axis=0) / 3
    ci = np.column_stack([_percentile(ordered, q) for q in (1, 39)])
    return sites.sum((0, 1)) / 3, ci


def _summary(truth, predictions, scores):
    conflict = truth[:, 0] != truth[:, 1]
    eq(conflict.sum((1, 2)), [128] * 3)
    active = scores > 0
    tp = (active & conflict[:, None]).sum((-2, -1))
    fp = (active & ~conflict[:, None]).sum((-2, -1))
    correct = predictions == truth[:, None, None, None]
    hits = correct.sum((-3, -2, -1))
    eq(hits[:, 0], hits[:, 2])
    count = correct[:, 0].sum(3)
    mask = conflict[:, None, None]
    both = (count == 2) & mask
    net = (count * mask).sum((-2, -1))
    agree = hits[:, 0] - net
    # The oracle is computed only during grading, using the high-only
    # control on conflicts and the common response on agreements.
    oracle = np.stack(
        (
            agree[:, :, 3] + net[:, :, 4],
            agree[:, :, 3],
            net[:, :, 4],
            both[:, :, 4].sum((-2, -1)),
        ),
        axis=-1,
    )
    effect, ci = _bounds(count, both)
    pairs = both.sum((-2, -1))
    gain = hits[:, 0, 0, 0] - hits[:, 0, 0, 2]
    improved = (
        (pairs[:, 0, 0] - pairs[:, 0, 2] >= 8).all()
        and (agree[:, 0, 0] >= agree[:, 0, 2] - 4).all()
        and (gain >= 0).all()
        and ci[0, 0] > 0
    )
    direct = hits[:, 0, 0, 0, None] - hits[:, 0, 1:, 1]
    candidate = (
        improved
        and (pairs[:, 0, 0] >= 80).all()
        and (direct >= 8).all()
        and (ci[2:, 0] > 0).all()
    )
    return {
        "hits": hits,
        "agree": agree,
        "conflict": net,
        "both": pairs,
        "tp": tp,
        "fp": fp,
        "oracle": oracle,
        "effect": effect,
        "ci": ci,
        "improved": np.asarray(improved),
        "candidate": np.asarray(candidate),
    }


def check(train, labels, panels, data, fit, policy, score):
    eq(d.limit.ARMS, READERS)
    eq(d.MODES, ("hidden", "report", "original", "mean", "rank"))
    units, alpha = _fit(train, labels, fit)
    truth, values = data["truth"], data["values"]
    scores = np.empty((3, 2, 64, 4))
    pred = np.empty((3, 3, 3, 5, 2, 64, 4), bool)
    for i, (panel, raw, ref) in zip(range(3), panels, strict=True):
        scores[i], pred[i] = _panel(panel, raw, ref, values[i], truth[i], units, alpha)
    if (
        policy["score"].shape != scores.shape
        or policy["score"].dtype != np.float64
        or policy["pred"].shape != pred.shape
        or policy["pred"].dtype != np.int8
    ):
        raise ValueError("Bad predicted score or decision array")
    np.testing.assert_allclose(
        policy["score"], scores, rtol=0, atol=1e-10, equal_nan=False
    )
    eq(policy["score"] > 0, scores > 0)
    eq(policy["pred"], pred)
    expected = _summary(truth, pred, scores)
    for key, value in expected.items():
        if score[key].shape != value.shape or score[key].dtype.kind != value.dtype.kind:
            raise ValueError(f"Invalid {key} result")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=0, atol=1e-10, equal_nan=False
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        **{k: expected[k] for k in ("effect", "ci", "improved", "candidate")},
    }


def report():
    stages = (9192, 9224, 9226, 9227, 9238, 9239, 9252, 9253, 9260, 9263, 9264, 9265)
    center = d.limit.center
    only, gate = center.prev, center.prev.gate
    return {
        "run": 9266,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in stages],
        "layout": "Rebuilt normalized differences, verified ridge equations, replayed all endpoint and routing decisions and checked conflict diagnostics, oracle, stratified intervals and criteria.",
    }, check(
        gate.read(9224),
        gate.old.prev.read(9192)["labels"],
        (
            (panel, panel.read(n), panel.read(n + 1))
            for panel, n in ((gate, 9226), (only, 9238), (center, 9252))
        ),
        d.limit.read(9260),
        d.read(9263),
        d.read(9264),
        d.read(9265),
    )


if __name__ == "__main__":
    d.io.save(d.file(9266, "verify"), *report())
