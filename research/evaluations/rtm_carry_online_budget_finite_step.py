"""R5016. Establish a finite safe step without assuming reader independence."""

import json
from fractions import Fraction as F

import rtm_carry_online_budget_agreement_game as game

t = game.t
REG = "b655267ef905daf7e9e0831d13c75fde9135b8f7"
LOCK = "1e777f9c270e2059136ad66fad1f7f61c0c710b489b5e6c547dc31da488f93cb"
SIDE = ("probability", "corrected")
EXTRA = ("internal", "direct", "relationOff", "untied")


def certify(policy, cols, c, rows, keys):
    if policy["status"] != "positiveSlope":
        return {"step": "0"}
    v = {k: F(x) for k, x in policy["direction"].items()}
    assert min(v.values()) > 0 and sum(v.values()) == 1
    slopes = [sum(x * cols[k][i] for k, x in v.items()) for i in range(len(rows))]
    assert slopes == [F(y) for y in policy["lower"]] and min(slopes) > 0
    # E[(sum_i v_i delta_i)^2] <= sum_i v_i E[delta_i^2] when v is a simplex.
    upper = [F(0)] * len(rows)
    for label, x in v.items():
        method, arm, mode, sign, state, time, corner, act = label.split("/")
        g = game.s.GROUPS.index(f"{sign}/{state}/{time}")
        j = int(corner, 2) * 2 + ("usual", "fast").index(act)
        for i, (panel, k) in enumerate(rows):
            start = game.PANELS.index(panel) * 4
            values = c[
                start : start + 4,
                t.MODES.index(mode),
                g,
                keys.index(k),
                t.ARMS.index(arm),
                t.METHODS.index(method),
                j,
            ]
            upper[i] += x * sum(map(F, values)) / 4
    assert min(upper) > 0
    step = min(F(1), min(l / (2 * q) for l, q in zip(slopes, upper, strict=True)))
    floor = [step * (l - step * q) for l, q in zip(slopes, upper, strict=True)]
    assert min(floor) > 0
    return {
        "step": str(step),
        "squaredChangeBounds": list(map(str, upper)),
        "gainBounds": list(map(str, floor)),
        "minimum": float(min(floor)),
    }


def report():
    p = t.path("5014-sign-bound.json")
    assert t.sha(p) == LOCK
    prev = json.loads(p.read_text())
    keys, b, c, files = game.load(t.ROOT)
    assert files == prev["files"]
    rows = [(p, k) for p in game.PANELS for k in keys if not k.endswith("/all")]
    names = [p + "/" + k for p, k in rows]
    assert len(rows) == 40
    cols = {k: v for k, v in game.pool(keys, b, c, rows).items() if v is not None}
    assert len(cols) == 2784
    side = {k: v for k, v in cols.items() if k.split("/")[0] in SIDE}
    single = {
        k: v for k, v in side.items() if k.split("/")[1:3] == [t.ARMS[0], t.MODES[0]]
    }
    assert set(side.values()) == set(single.values())
    results = {}

    def test(name, pool):
        rec = game.prior.solve(pool, names)
        rec["finite"] = certify(rec, pool, c, rows, keys)
        results[name] = rec
        return F(rec["exactMargin"])

    base = test("side", single)
    top = prev["results"]["joint"]["all"]["both"]
    for m in EXTRA:
        for arm in t.ARMS:
            for mode in t.MODES:
                prefix = f"{m}/{arm}/{mode}"
                subset = {k: v for k, v in cols.items() if k.startswith(prefix + "/")}
                assert subset
                value = test(prefix, single | subset)
                assert base <= value <= F(top["exactMargin"])
    return {
        "run": 5016,
        "registration": REG,
        "source": LOCK,
        "results": results,
        "unrestricted": certify(top, cols, c, rows, keys),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
