"""BARIUM. Exact minimal states for forecasts and named source corrections."""

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, product

SIGNS = (-1, 1)
IDS = ("N0", "N1", "N2", "N3", "P", "C")
EVENTS = tuple(product((-2, 0, 2), SIGNS, SIGNS))
EXTRAS = (("none", 0), ("P", -1), ("P", 1), ("C", -1), ("C", 1))


def totals(row):
    return sum(row[:4]), row[4], row[5]


def toggle(row, i):
    return row[:i] + (-row[i],) + row[i + 1 :]


def hypotheses(sums, extra):
    """Relative integer likelihoods. All omitted denominators are common."""
    n, p, c = sums
    kind, sign = extra
    for h, d in product(SIGNS, repeat=2):
        positive = (n + 4) // 2
        votes = (2 + h * d) ** positive * (2 - h * d) ** (4 - positive)
        probe = {"none": 1, "P": 2 + h * sign, "C": 3 + 2 * d * sign}[kind]
        yield h, d, (2 + h) * votes * (2 + h * p) * (3 + 2 * d * c) * probe


@cache
def means(sums, extra, event):
    x, y, j = event
    nx = (x + 2) // 2
    out = [0] * 4
    mass = 0
    for h, d, prior in hypotheses(sums, extra):
        for a, b, w in product(SIGNS, repeat=3):
            u = a * w
            votes = (2 + u) ** nx * (2 - u) ** (2 - nx)
            weight = (
                prior
                * (4 + 3 * h * a * b)
                * votes
                * (4 + 3 * b * d * w * y)
                * (4 + 3 * w * j)
            )
            mass += weight
            for i, value in enumerate((a, b, a * b, w)):
                out[i] += weight * value
    return tuple(Fraction(v, mass) for v in out)


def response(sums, extra, event, mode):
    m = means(sums, extra, event)
    return m if mode == "means" else tuple(1 if v >= 0 else -1 for v in m)


def signature(row, extras, mode):
    return tuple(
        response(totals(row), extra, event, mode)
        for extra in extras
        for event in EVENTS
    )


def label(outputs):
    keys = {}
    return {row: keys.setdefault(out, len(keys)) for row, out in outputs.items()}


def refine(outputs):
    """Depth k partitions agree on every correction word of length <= k."""
    labels = label(outputs)
    counts = [len(set(labels.values()))]
    width = len(next(iter(labels)))
    while True:
        refined = label(
            {
                row: (key, *(labels[toggle(row, i)] for i in range(width)))
                for row, key in labels.items()
            }
        )
        if refined == labels:
            return counts, labels
        labels = refined
        counts.append(len(set(labels.values())))


def difference(left, right, extras, mode):
    for extra, event in product(extras, EVENTS):
        a, b = (response(totals(row), extra, event, mode) for row in (left, right))
        if a != b:
            return {
                "extra": extra,
                "event": event,
                "values": [list(map(str, v)) for v in (a, b)],
            }
    raise AssertionError("identical signatures")


def correction_witness(outputs, extras, mode):
    # A shared correction word cannot be simulated by a summary of the sums.
    for i, name in enumerate(IDS):
        for a, b in combinations(outputs, 2):
            if totals(a) != totals(b):
                continue
            left, right = toggle(a, i), toggle(b, i)
            if outputs[left] != outputs[right]:
                return {
                    "histories": [a, b],
                    "flip": name,
                    **difference(left, right, extras, mode),
                }
    return None


def profile(rows, extras, mode):
    outputs = {r: signature(r, extras, mode) for r in rows}
    steps, final = refine(outputs)
    immediate = label(outputs)
    grouped = {(totals(r), immediate[r]) for r in rows}
    edited = {(totals(r), final[r]) for r in rows}
    distinct = len({totals(r) for r in rows})
    return {
        "classes_by_edit_depth": steps,
        "bits_by_edit_depth": [(k - 1).bit_length() for k in steps],
        "immediate_sizes": sorted(Counter(immediate.values()).values()),
        "stable_sizes": sorted(Counter(final.values()).values()),
        "sums_suffice": len(grouped) == distinct,
        "sums_suffice_for_edits": len(edited) == distinct,
        "correction_witness": correction_witness(outputs, extras, mode),
    }


def additional_witness(rows, mode):
    before = {r: signature(r, EXTRAS[:1], mode) for r in rows}
    after = {r: signature(r, EXTRAS[1:], mode) for r in rows}
    for a, b in combinations(rows, 2):
        if before[a] == before[b] and after[a] != after[b]:
            return {"histories": [a, b], **difference(a, b, EXTRAS[1:], mode)}
    return None


def audit():
    rows = tuple(product(SIGNS, repeat=len(IDS)))
    scenarios = {
        "now": EXTRAS[:1],
        "with_optional_probe": EXTRAS,
        "after_one_probe": EXTRAS[1:],
    }
    for kind, sign in EXTRAS[1:]:
        scenarios[f"{kind}{sign:+d}"] = ((kind, sign),)
    results = {}
    for mode in ("means", "signs"):
        results[mode] = {
            k: profile(rows, options, mode) for k, options in scenarios.items()
        }
        results[mode]["probe_witness"] = additional_witness(rows, mode)
    return {
        "ids": IDS,
        "histories": len(rows),
        "sums": len({totals(r) for r in rows}),
        "target_events": len(EVENTS),
        "states": results,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
