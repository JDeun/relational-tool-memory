"""WOODLARK. Optimistic layer-zero storage and multiplication ledger.

Projection slices include all six maps even for a single value head.
Output weights for a slice count its columns contributing to a width-3072
output, not the rest of that output. A lone head only supplies a read
before group normalization. The lookup route omits the output map and
assumes fixed, context-independent inputs to layer zero and perfect hits,
except for the explicit one-miss route. No table construction is charged.

Count full padded convolution taps, one decay, three predictions, beta
scalings and outer products, and one query per token. Exclude nonlinear
gates, normalization, routing, feature extraction, extra writes, biases,
temporary buffers and lookup/index overhead. Also show the lower count
omitting decay and beta scalings. The direct score explicitly scales
(1+dot) by 1/2, squares and multiplies by the anchor coefficient. A
separate folded cost absorbs 1/4 into the coefficient. All sparse anchor
coordinates are visited. No accuracy, wall time, RSS or lower bound claim.
"""

import json
from fractions import Fraction as F

WIDTH = 3072
KEY = 64
VALUE = 32
UPDATES = 3
TAPS = 4
SLICES = {"all": (8, 96), "group": (1, 12), "head": (1, 1)}
TYPES = (32, 128, 512, 2048, 8192)
LENGTHS = (16, 64, 256)


def direct():
    anchors, active = 512, 24
    fields = anchors * active
    return {
        "features": 4096,
        "anchors": anchors,
        "activePerAnchor": active,
        "index32": fields,
        "fp32": fields + anchors,
        "bytes": 4 * (2 * fields + anchors),
        "dot": fields,
        "scale": anchors,
        "square": anchors,
        "weight": anchors,
        "multiplications": fields + 3 * anchors,
        "folded": fields + 2 * anchors,
    }


def widths(groups, heads):
    return {
        "q": groups * KEY,
        "k": groups * KEY * UPDATES,
        "v": heads * VALUE * UPDATES,
        "a": heads,
        "b": heads * UPDATES,
        "z": heads * VALUE,
    }


def size(n):
    return {"elements": n, "bytes": 4 * n}


def storage(groups, heads):
    dims = widths(groups, heads)
    total = sum(dims.values())
    packed = dims["q"] + dims["k"] + dims["v"]
    base = WIDTH * total
    output = WIDTH * heads * VALUE
    conv = TAPS * packed
    history = (TAPS - 1) * packed
    state = heads * KEY * VALUE
    common = conv + history + state
    lookups = {}
    for n in TYPES:
        table = total * n
        lookups[str(n)] = {
            "table": size(table),
            "tableSmallerThanInput": table < base,
            "hitOnly": size(common + table),
            "retainInputOnMiss": size(common + table + base),
            "retainSmallerThanBaseline": table < output,
        }
    return {
        "widths": dims,
        "inputByMap": {k: size(WIDTH * w) for k, w in dims.items()},
        "input": size(base),
        "outputColumns": size(output),
        "conv": size(conv),
        "history": size(history),
        "state": size(state),
        "baseline": size(common + base + output),
        "maxTypesSmallerThanInput": WIDTH - 1,
        "maxTypesRetainedSmallerThanBaseline": (output - 1) // total,
        "lookups": lookups,
    }


def operations(groups, heads):
    dims = widths(groups, heads)
    state = heads * KEY * VALUE
    each = {
        "input": WIDTH * sum(dims.values()),
        "outputColumns": WIDTH * heads * VALUE,
        "conv": TAPS * (dims["q"] + dims["k"] + dims["v"]),
        "decay": state,
        "prediction": UPDATES * state,
        "beta": UPDATES * heads * VALUE,
        "outer": UPDATES * state,
        "query": state,
    }
    baseline = sum(each.values())
    lookup = baseline - each["input"] - each["outputColumns"]
    return {
        **each,
        "baseline": baseline,
        "lookup": lookup,
        "lookupWithoutScalings": lookup - each["beta"] - each["decay"],
    }


def thresholds(group, direct_one, count):
    """G is the entire attempted sequence cost, D is one direct read.

    Early: G + (1-f)*nD equals nD at f=G/(nD), where f bypasses
    *all* direct work. Add after k direct reads: kD+pG equals nD at
    p=(n-k)D/G. This requires displacing n-k reads on the reference
    path. With k=n any positive addition increases cost.
    """
    baseline = direct_one * count
    return {
        "direct": baseline,
        "cheaperEvenIfAlwaysRun": group < baseline,
        "earlyBypassThreshold": F(group, baseline),
        "selectiveAfterKThresholds": [
            F(baseline - k * direct_one, group) for k in range(count + 1)
        ],
        "extraIfAddedEveryTime": group,
        "allDirectPlusGroup": baseline + group,
    }


def compare(cost, unit):
    return {str(n): thresholds(cost, unit, n) for n in (1, 2, 3)}


def study():
    ref = direct()
    slices, summary = {}, {}
    for name, shape in SLICES.items():
        mem = storage(*shape)
        ops = operations(*shape)
        sequences = {}
        for length in LENGTHS:
            lookup = length * ops["lookup"]
            miss = lookup + ops["input"]
            lower = length * ops["lookupWithoutScalings"]
            baseline = length * ops["baseline"]
            sequences[str(length)] = {
                "baseline": baseline,
                "lookup": lookup,
                "oneMiss": miss,
                "lookupWithoutScalings": lower,
                "vsDirect": compare(lookup, ref["multiplications"]),
                "vsFoldedDirect": compare(lookup, ref["folded"]),
                "oneMissVsDirect": compare(miss, ref["multiplications"]),
                "baselineVsDirect": compare(baseline, ref["multiplications"]),
                "withoutScalingsVsDirect": compare(lower, ref["multiplications"]),
            }
        slices[name] = {
            "groups": shape[0],
            "heads": shape[1],
            "storage": mem,
            "perToken": ops,
            "sequences": sequences,
        }
        shortest = sequences[str(min(LENGTHS))]
        summary[name] = {
            "fullGroupAvailable": shape[1] == 12 * shape[0],
            "baselineBytes": mem["baseline"]["bytes"],
            "lookupPerToken": ops["lookup"],
            "lookup16": shortest["lookup"],
            "lookup16VsThree": shortest["vsDirect"]["3"],
            "anyEarlySaving": shortest["lookupWithoutScalings"]
            < 3 * ref["multiplications"],
            "maxTypesRetainedSmallerThanBaseline": mem[
                "maxTypesRetainedSmallerThanBaseline"
            ],
        }
    return {
        "summary": {
            "maxTypesSmallerThanInput": WIDTH - 1,
            "directOnce": ref["multiplications"],
            "directBytes": ref["bytes"],
            "slices": summary,
        },
        "slices": slices,
        "direct": ref,
        "note": (
            "FP32. Head output columns are a dimension-only comparison, not a normalized output. "
            "One miss retains all six input matrices and runs them on one token. "
            "Early savings require a bypass fraction strictly ABOVE the listed threshold. "
            "Selective savings require a fraction strictly BELOW entry k after paying k direct reads "
            "instead of n. The last entry k=n is zero, so a pure add-on never saves work. "
            "Thresholds are uncapped. AnyEarlySaving uses the shortest lookup without decay or "
            "beta scaling versus three explicit direct reads. No runtime or RSS measured."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), default=str, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
