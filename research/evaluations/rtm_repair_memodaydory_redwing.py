"""REDWING. Separate answer changes from changes to the fallback mask.

Probabilities are integer eighths and the first field's weight is in
quarters. This symmetric truth table is not an accuracy benchmark.
"""

import json
from itertools import product

WEIGHTS = {1: "1/4", 2: "1/2", 3: "3/4"}
CONTRASTS = ("own", "fixedClean", "fixedWrite", "routeClean", "routeWrite")


def field(c, w, r):
    """Two mask bits, then (clean, written) under each mask in turn."""
    mc = abs(c - 4) < 2
    mw = abs(w - 4) < 2
    return (
        int(mc),
        int(mw),
        r if mc else c,
        r if mc else w,
        r if mw else c,
        r if mw else w,
    )


def buckets(k, settings):
    """Aggregate by two masks and four predictions before counting contrasts."""
    other = 4 - k
    table = [(row, *field(*row)) for row in settings]
    counts = [0] * 256
    witnesses = {}
    for first, mc, mw, a, b, c, d in table:
        ta, tb, tc, td = 16 - k * a, 16 - k * b, 16 - k * c, 16 - k * d
        high = (mc << 5) | (mw << 7)
        for second, nc, nw, x, y, z, u in table:
            # Low four bits encode predictions. Next two bits encode the
            # clean mask and the top two the write mask (first field high).
            code = (
                high
                | (nc << 4)
                | (nw << 6)
                | ((other * x > ta) << 3)
                | ((other * y > tb) << 2)
                | ((other * z > tc) << 1)
                | (other * u > td)
            )
            if not counts[code]:
                witnesses[code] = (first, second)
            counts[code] += 1
    return [(i, n, witnesses[i]) for i, n in enumerate(counts) if n]


def decode(code):
    return (code >> 4) & 3, code >> 6, tuple((code >> i) & 1 for i in (3, 2, 1, 0))


def differences(bits):
    a, b, c, d = bits
    return d - a, b - a, d - c, c - a, d - b


def effects(up, down):
    return {
        "changed": up + down,
        "up": up,
        "down": down,
        "switched": {"fixed": up, "lost": down},
        "falseEdit": {"fixed": down, "lost": up},
    }


def summarize(rows, k=None):
    total = 0
    moves = {name: [0, 0] for name in CONTRASTS}
    subset = {name: [0, 0] for name in CONTRASTS}
    same = [0, 0, 0]
    opposite = hidden = raw_c = raw_w = raw_both = raw_changes = 0
    route_masks = [0, 0, 0]
    examples = {}
    for code, n, pair in rows:
        total += n
        mc, mw, bits = decode(code)
        deltas = differences(bits)
        own, clean, write, route_clean, route_write = deltas
        if own != clean + route_write or own != route_clean + write:
            raise ArithmeticError("invalid contrast decomposition")
        for name, v in zip(CONTRASTS, deltas, strict=True):
            if v:
                moves[name][int(v < 0)] += n
                if own:
                    subset[name][int(v < 0)] += n
        if own:
            if clean not in (0, own) or write not in (0, own):
                raise ArithmeticError("binary change in impossible direction")
            same[int(clean == own) + int(write == own)] += n
        cancellation = clean * write < 0
        routing = bool(own and not clean and not write)
        if routing:
            route_masks[(mc ^ mw).bit_count()] += n
        opposite += n * cancellation
        hidden += n * int(not own and bool(clean or write))
        raw_c += n * (mc == 3)
        raw_w += n * (mw == 3)
        raw_both += n * (mc == mw == 3)
        if (mc == 3 and clean) or (mw == 3 and write) or (mc == mw == 3 and own):
            raw_changes += n
        if k is not None and (cancellation or routing):
            name = "oppositeFixed" if cancellation else "routingOnly"
            if name not in examples:
                examples[name] = {
                    "first": pair[0],
                    "second": pair[1],
                    "weight": WEIGHTS[k],
                    "masks": [mc, mw],
                    "answers": bits,
                    "deltas": dict(zip(CONTRASTS, deltas, strict=True)),
                }
    if (
        raw_changes
        or sum(same) != sum(moves["own"])
        or sum(route_masks) != same[0]
        or route_masks[0]
    ):
        raise ArithmeticError("inconsistent mask counts")
    return {
        "conditions": total,
        "all": {key: effects(*x) for key, x in moves.items()},
        "withinOwnChanges": {key: effects(*x) for key, x in subset.items()},
        "sameDirection": {"neither": same[0], "once": same[1], "twice": same[2]},
        "routingOnly": same[0],
        "routingOnlyOneMaskBit": route_masks[1],
        "routingOnlyBothMaskBits": route_masks[2],
        "oppositeFixed": opposite,
        "ownStableButFixedChanged": hidden,
        "allRaw": {
            "cleanMask": raw_c,
            "writeMask": raw_w,
            "bothMasks": raw_both,
            "violations": raw_changes,
        },
    }, examples


def study():
    settings = tuple(product(range(9), repeat=3))
    combined = []
    weights = {}
    examples = {}
    for k, name in WEIGHTS.items():
        rows = buckets(k, settings)
        summary, witness = summarize(rows, k)
        if summary["conditions"] != 9**6:
            raise ArithmeticError("incomplete grid")
        combined.extend(rows)
        weights[name] = summary
        examples[name] = witness
    return {
        "summary": summarize(combined)[0],
        "byWeight": weights,
        "examples": examples,
        "note": (
            "Fields are (clean,write,raw) in eighths. Masks use bit 2 for first and bit 1 for second. "
            "Answers are clean and write under the clean mask, then clean and write under the write mask. "
            "Route contrasts change the mask at a fixed model. Targets 1 and 0 are paired for the same event. "
            "These counts describe symmetric truth tables, not model performance."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
