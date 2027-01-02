"""BERYL. Exact price envelope for a single linkage marker."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product
from typing import NamedTuple

import rtm_repair_memodaydory_jasper as j


class Line(NamedTuple):
    name: str
    intercept: Q
    requests: Q

    def value(self, price):
        return self.intercept - price * self.requests


def enumerate_paths(laws, start, marks):
    """Order ties by skip, probe 7, probe 8, then buy before probing."""
    yield "none:0", [j.terminal(laws, start, j.PRIOR, "none")]
    for pos, slots in zip((7, 8), j.SLOTS[1:], strict=True):
        for flags in product((0, 1), repeat=2):
            leaves = []
            for offset, request in zip(slots, flags, strict=True):
                if request:
                    leaves.extend(
                        j.terminal(laws, start + offset, w, "post") for w in marks
                    )
                else:
                    leaves.append(j.terminal(laws, start + offset, j.PRIOR, "none"))
            # A post-probe mask uses the outcome order 0, 1.
            label = f"post:{pos}:{flags[0]}{flags[1]}" if any(flags) else f"none:{pos}"
            yield label, leaves
    for choices in product(range(3), repeat=len(marks)):
        # Pre-purchase positions use marker order 0, 1, then missing if possible.
        label = "pre:" + "".join("078"[i] for i in choices)
        yield (
            label,
            [
                j.terminal(laws, start + offset, w, "pre")
                for w, i in zip(marks, choices, strict=True)
                for offset in j.SLOTS[i]
            ],
        )


def lines(book, laws, start, marks, n):
    weight = sum(j.combined(laws, start, j.PRIOR))
    out = []
    for name, leaves in enumerate_paths(laws, start, marks):
        mass = sum(sum(j.combined(laws, x.index, x.weight)) for x in leaves)
        if mass != weight:
            raise ArithmeticError("incomplete policy")
        free = j.net(book, laws, leaves, n, Q(0))
        full = j.net(book, laws, leaves, n, Q(1))
        if not out:
            baseline = free
        # Measure conditional gains over skip in multiples of a single probe fee.
        scale = book.mass * weight
        out.append(Line(name, (free - baseline) / scale, (free - full) / scale))
    return out


def region(line, others):
    """Closed set where this line attains the upper envelope, including ties."""
    lo, hi = Q(0), Q(1)
    for other in others:
        slope = line.requests - other.requests
        gap = line.intercept - other.intercept
        if slope > 0:
            hi = min(hi, Q(gap, slope))
        elif slope < 0:
            lo = max(lo, Q(gap, slope))
        elif gap < 0:
            return None
        if lo > hi:
            return None
    return lo, hi


def winners(lines, price):
    best = max(line.value(price) for line in lines)
    return [line for line in lines if line.value(price) == best]


def envelope(lines):
    active = {line: r for line in lines if (r := region(line, lines)) is not None}
    cuts = sorted({price for r in active.values() for price in r})
    if not cuts or cuts[0] != 0 or cuts[-1] != 1:
        raise ArithmeticError("domain")
    points = []
    for price in cuts:
        ties = winners(lines, price)
        if ties != [line for line, (lo, hi) in active.items() if lo <= price <= hi]:
            raise ArithmeticError("boundary mismatch")
        points.append(
            {
                "c": str(price),
                "choice": ties[0].name,
                "ties": [t.name for t in ties],
                "isolated": [t.name for t in ties if active[t][0] == active[t][1]],
            }
        )
    intervals = []
    ceiling = None
    for lo, hi in pairwise(cuts):
        ties = winners(lines, (lo + hi) / 2)
        chosen = ties[0]
        if any(t[1:] != chosen[1:] for t in ties):
            raise ArithmeticError("interior crossing")
        if any(chosen not in winners(lines, p) for p in (lo, hi)):
            raise ArithmeticError("interior line")
        if chosen.requests:
            ceiling = str(hi)
        intervals.append(
            {
                "lo": str(lo),
                "hi": str(hi),
                "choice": chosen.name,
                "timing": chosen.name.split(":")[0],
                "requests": str(chosen.requests),
                "intercept": str(chosen.intercept),
            }
        )
    return {"max_c": ceiling, "points": points, "intervals": intervals}


def study():
    worlds = j.a.laws()
    book = j.a.z.compile_book()
    rows = []
    for (h, n), m in product(j.USES.items(), j.MISSING):
        laws = [worlds[key][h] for key in j.DEVICES]
        marks = j.marks(Q(1, 16), m)
        for w in range(8):
            candidates = lines(book, laws, 5 * w, marks, n)
            rows.append(
                {
                    "h": h,
                    "m": str(m),
                    "word": f"{w:03b}",
                    "policies": len(candidates),
                    **envelope(candidates),
                }
            )
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
