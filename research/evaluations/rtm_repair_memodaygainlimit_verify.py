"""R9262. Direct integer verification of every gain boundary and open interval."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaycenterwrite_verify as center
import rtm_repair_memodaygainlimit_data as d
import rtm_repair_memodaygate_verify as gate
import rtm_repair_memodayonly_verify as only
from rtm_repair_memodaylater_verify import _paired

eq = np.testing.assert_array_equal
READERS = ("alone", "concat", "post")


def _inputs(data):
    eq(d.ARMS, READERS)
    eq(d.PANELS, (9227, 9239, 9253))
    values, truth = data["values"], data["truth"]
    if (
        values.shape != (3, 3, 2, 64, 4)
        or values.dtype != np.float64
        or truth.shape != (3, 2, 64, 4)
        or truth.dtype != np.int8
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected three panels of finite scores and binary targets")
    panels = (
        (d.center.prev.gate, gate, 9223, 9227, gate.orchestra + gate.inn),
        (d.center.prev, only, 9237, 9239, only.press + only.games),
        (d.center, center, 9251, 9253, center.pottery + center.botany),
    )
    for i, (panel, audit, source, reader, rows) in enumerate(panels):
        bank, policy = panel.read(source), panel.read(reader)
        text = np.asarray(rows).reshape(64, 5)
        eq(bank["questions"], text[:, 0])
        labels = _paired(
            source * 100 + 1,
            text[:, 1:],
            np.tile([1, 0, 1, 0], (64, 1)),
            bank["reports"],
        )
        eq(labels, panel.pairing()[1])
        signs = audit._join(bank)
        eq(policy["direction"], signs)
        use_b = (signs[0] < 0).astype(int)
        eq(
            truth[i],
            labels[np.arange(64)[None, :, None], np.arange(4), use_b[..., None]],
        )
        for j, name in enumerate(READERS):
            arm = panel.ARMS.index(name)
            eq(values[i, j], policy["scores"][0, arm])
            eq(values[i, j] > 0, policy["pred"][0, arm])


def _pairs(values, truth):
    # Both binary64 endpoints become Python integers under the same
    # strictly positive denominator. No further rounding or fixed-width math.
    a, b = values.reshape(2, -1).tolist()
    x, y = truth.reshape(2, -1).tolist()
    for left, right, u, v in zip(a, b, x, y, strict=True):
        p, q = left.as_integer_ratio()
        r, s = right.as_integer_ratio()
        yield p * s, r * q, u, v


def _evaluate(pairs, numerator, denominator):
    # Multiply each score by twice the positive denominator of the gain.
    # The strict test also covers identically zero scores and ties at roots.
    plus = denominator + numerator
    minus = denominator - numerator
    agree = conflict = different = both = 0
    for a, b, u, v in pairs:
        first = plus * a + minus * b > 0
        second = minus * a + plus * b > 0
        correct = (first == u) + (second == v)
        if u == v:
            agree += correct
        else:
            conflict += correct
            different += first != second
            both += correct == 2
    return agree + conflict, agree, conflict, different, both


def _grid(pairs):
    # For unequal endpoints the signed zeros are opposites. A common
    # zero contributes only the origin. Identical endpoints never switch.
    roots = {Fraction(0)}
    for a, b, _, _ in pairs:
        if a != b:
            roots.add(Fraction(abs(a + b), abs(a - b)))
    roots = sorted(roots)
    rows = []
    for i, left in enumerate(roots):
        p, q = left.as_integer_ratio()
        rows.append(_evaluate(pairs, p, q))
        # A mediant lies strictly between consecutive distinct fractions.
        # The formal right endpoint 1/0 selects a point in the final ray.
        r, s = roots[i + 1].as_integer_ratio() if i + 1 < len(roots) else (1, 0)
        rows.append(_evaluate(pairs, p + r, q + s))
    return roots, np.asarray(rows, np.int64)


def _schema(score):
    for name, size in (
        ("roots", (257,)),
        ("curve", (514, 5)),
        ("checks", (2, 5)),
        ("best", ()),
        ("loss", ()),
        ("peak", ()),
        ("possible", ()),
        ("oracle", ()),
    ):
        a = score[name]
        if a.shape != (3, 3, *size):
            raise ValueError(f"Invalid {name} dimensions")
        if name == "roots":
            if a.dtype.kind != "U":
                raise ValueError("Expected rational strings")
        elif a.dtype != (np.bool_ if name == "possible" else np.int64):
            raise ValueError(f"Invalid {name} dtype")


def check(data, score):
    _inputs(data)
    _schema(score)
    best = np.empty((3, 3), np.int64)
    for i, j in np.ndindex(best.shape):
        pairs = tuple(_pairs(data["values"][i, j], data["truth"][i]))
        roots, curve = _grid(pairs)
        eq(score["roots"][i, j], [str(g) for g in roots] + [""] * (257 - len(roots)))
        eq(score["curve"][i, j, : len(curve)], curve)
        eq(
            score["curve"][i, j, len(curve) :],
            np.full((514 - len(curve), 5), -1, np.int64),
        )
        checks = np.asarray([_evaluate(pairs, g, 1) for g in (1, 3)])
        eq(score["checks"][i, j], checks)

        hits, agree, conflict, different, both = curve.T
        eq(conflict, 128 + 2 * both - different)
        loss = checks[0, 1] - agree
        best[i, j] = both[loss <= 4].max()
        eq(score["loss"][i, j], loss[both >= 80].min(initial=513))
        eq(score["peak"][i, j], hits.max())
        # A nonnegative gain cannot flip the endpoint ordering. Every
        # correctly oriented conflict can be separated on the last ray.
        oriented = sum((a - b) * (u - v) > 0 for a, b, u, v in pairs)
        eq(score["oracle"][i, j], oriented)
        eq(both[-1], oriented)
        eq(both.max(), oriented)
    eq(score["best"], best)
    eq(score["possible"], best >= 80)
    return {"reproduced": np.asarray(True), "best": best, "possible": best >= 80}


def report():
    return {
        "run": 9262,
        "registration": d.REG,
        "sources": [
            d.PINS[n] for n in (9223, 9227, 9237, 9239, 9251, 9253, 9260, 9261)
        ],
        "layout": "Reconstructed clean endpoints and targets, then scored each exact boundary and intervening mediant directly with Python integers. Verified feasibility, minimum signed losses, peaks and orientation bounds.",
    }, check(d.read(9260), d.read(9261))


if __name__ == "__main__":
    d.io.save(d.file(9262, "verify"), *report())
