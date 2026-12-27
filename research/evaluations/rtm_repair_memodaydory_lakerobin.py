"""What input swaps and partial sensor replacement cannot identify."""

import json

import rtm_repair_memodaydory_sandowl as s


def tv(a, b):
    return sum(abs(v - b[k]) for k, v in a.items()) / 2


def study():
    base = s.BASE
    swapped = (*base[:2], base[3], base[2], *base[4:])
    drift = (base[0], s.Q(1, 4), *base[2:])
    rows = {}
    for mode in ("none", "shared", "separate", "both"):
        a = s.table(base, mode)
        signs = (1, -1, -1, 1, -1, -1)
        b = s.table(base, mode, signs)
        assert all(
            b[tuple(v * t for v, t in zip(k, signs, strict=True))] == a[k] for k in a
        )
        rows[mode] = [tv(a, s.table(w, mode)) for w in (swapped, drift)]
    assert (
        rows["none"] == [0, 0]
        and rows["shared"][0] == 0
        and rows["separate"][1] == 0
        and min(rows["both"]) > 0
    )
    fixed = []
    for x in s.SIGNS:
        fixed.append({"sign": x, "constant": [x, x], "multiplicative": [x, -x]})
    return {
        "distance": rows,
        "reference": base,
        "alternatives": [swapped, drift],
        "noiseless": fixed,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
