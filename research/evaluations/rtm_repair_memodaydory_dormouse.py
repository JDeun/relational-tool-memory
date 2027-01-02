"""DORMOUSE. Fixed-token repair costs in layer 4, per sequence."""

import json
from typing import NamedTuple

LAYOUTS = ((1, 2, 3), (1, 4, 8), (1, 10, 24), (0, 15, 31))
EDITS = ((0, 2), (0, 1, 2))
REPEATS = (1, 2, 4, 16)
LENGTH = 32
D, V, H, G, J, K = 3, 2, 4, 2, 3, 4
MATRIX = H * D * V
BASIS = H * D * D
VALUES = H * J * V
KEYS = G * J * D
QUERY = G * D
PACKED = VALUES + KEYS + QUERY
TAIL = (K - 1) * PACKED
GATES = H * (J + 1)  # beta and exponential decay


class Ops(NamedTuple):
    mul: int
    add: int

    def plus(self, other):
        return Ops(self.mul + other.mul, self.add + other.add)

    def times(self, n):
        return Ops(self.mul * n, self.add * n)


def advance(columns, fresh):
    # Once per token, decay the whole matrix. Each update has a dot product,
    # an optional innovation subtraction, beta scaling and a rank-one update.
    return Ops(D + J * (2 * D + 1), J * (2 * D - 1 + int(fresh))).times(H * columns)


ZERO = Ops(0, 0)
CONV = Ops(K, K - 1).times(PACKED)
UPDATE = advance(V, True)
STEP = CONV.plus(UPDATE)
DELTA = advance(V, False)
BUILD = advance(D, False)
APPLY = Ops(D, D - 1).times(MATRIX)
ENDPOINTS = Ops(0, 2 * MATRIX)


def intervals(edits, length=LENGTH):
    """Boundaries are before token i, with length denoting the final cache."""
    points = sorted(set(edits))
    if not points or points[0] < 0 or points[-1] >= length:
        raise ValueError("expected at least one valid edit")
    windows = []
    for start in points:
        end = min(start + K, length)
        if windows and start <= windows[-1][1]:
            start = windows.pop()[0]
        windows.append((start, end))
    stops = [a for a, _ in windows[1:]] + [length]
    gaps = [(b, c) for (_, b), c in zip(windows, stops, strict=True) if b < c]
    return windows, gaps


class Gap(NamedTuple):
    prepare: Ops
    online: Ops
    coefficients: int
    state_count: int
    tail_count: int

    def work(self, repeats):
        return self.prepare.plus(self.online.times(repeats))

    def elements(self):
        return self.coefficients + MATRIX * self.state_count + TAIL * self.tail_count


def gap_costs(length, count=1):
    """Totals over disjoint gaps. Incoming state and tail are live."""
    if length < count or count < 0 or (count == 0 and length):
        raise ValueError("need one or more tokens per nonempty gap")
    ends = ENDPOINTS.times(count)
    return {
        "replay": Gap(ZERO, STEP.times(length), (PACKED + GATES) * length, 0, 0),
        # Reuse convolved keys and values in each gap, but still update the
        # entire state. Restore the original tail where each gap ends.
        "cached_replay": Gap(
            ZERO, UPDATE.times(length), (KEYS + GATES + VALUES) * length, 0, count
        ),
        "sequential": Gap(
            ZERO,
            DELTA.times(length).plus(ends),
            (KEYS + GATES) * length,
            2 * count,
            count,
        ),
        "map": Gap(
            BUILD.times(length),
            APPLY.times(count).plus(ends),
            BASIS * count,
            2 * count,
            count,
        ),
    }


def threshold(left, right, repeats, terminal=False):
    """First positive gap length with strict savings, separately by metric.

    Each saving is affine in length. A skipped terminal convolution also
    needs its stored final query to return the final hidden vector.
    """

    def savings(length):
        rows = gap_costs(length)
        a, b = rows[left], rows[right]
        x, y = a.work(repeats), b.work(repeats)
        extra = (
            QUERY * (int(right != "replay") - int(left != "replay")) if terminal else 0
        )
        return {
            "mul": y.mul - x.mul,
            "add": y.add - x.add,
            "mul_plus_add": sum(y) - sum(x),
            "coefficients": b.coefficients - a.coefficients,
            "retained": b.elements() - a.elements() + extra,
        }

    one, two = savings(1), savings(2)
    result = {}
    for metric, first in one.items():
        slope = two[metric] - first
        result[metric] = (
            1 if first > 0 else (2 + (-first) // slope if slope > 0 else None)
        )
    return result


def case(layout, edit):
    points = [layout[i] for i in edit]
    windows, gaps = intervals(points)
    affected = sum(b - a for a, b in windows)
    remaining = sum(b - a for a, b in gaps)
    first = windows[0][0]
    if affected + remaining != LENGTH - first:
        raise ArithmeticError("incorrect suffix partition")
    common = STEP.times(affected)
    # The projections at the edited positions are supplied afresh. Only
    # unedited projections within the affected windows are retained here.
    fixed = (affected - len(points)) * (PACKED + GATES)
    boundaries = sorted({i for pair in windows for i in pair} | {LENGTH})
    paths = {}
    for name, gap in gap_costs(remaining, len(gaps)).items():
        convolved = affected + (remaining if name == "replay" else 0)
        states = [first]
        tails = [first]
        if gap.state_count:
            states.extend(i for pair in gaps for i in pair)
        if gap.tail_count:
            tails.extend(b for _, b in gaps)
        query = QUERY if gaps and gaps[-1][1] == LENGTH and name != "replay" else 0
        retained = fixed + gap.elements() + MATRIX + TAIL + query
        paths[name] = {
            "prepare": gap.prepare._asdict(),
            "online_gaps": gap.online._asdict(),
            "online": common.plus(gap.online)._asdict(),
            "convolutions_per_repair": convolved,
            "storage": {
                "gap_coefficients": gap.coefficients,
                "state_at": states,
                "tail_at": tails,
                "states": len(states) * MATRIX,
                "tails": len(tails) * TAIL,
                "final_query": query,
                "window_inputs": fixed,
                "total": retained,
            },
            "repeats": {
                str(r): {
                    "gaps": gap.work(r)._asdict(),
                    "total": gap.work(r).plus(common.times(r))._asdict(),
                    "convolutions": convolved * r,
                }
                for r in REPEATS
            },
        }
    return {
        "layout": layout,
        "edit": edit,
        "windows": windows,
        "gaps": gaps,
        "affected": affected,
        "remaining": remaining,
        "common_per_repair": common._asdict(),
        "all_boundary_caches_if_saved": {
            "at": boundaries,
            "states": MATRIX * len(boundaries),
            "tails": TAIL * len(boundaries),
        },
        "paths": paths,
    }


def evaluate():
    comparisons = (
        ("map", "sequential"),
        ("map", "cached_replay"),
        ("sequential", "cached_replay"),
        ("map", "replay"),
        ("sequential", "replay"),
    )
    return {
        "elements": {
            "matrix": MATRIX,
            "tail": TAIL,
            "packed": PACKED,
            "shared_keys": KEYS,
            "values": VALUES,
            "query": QUERY,
            "beta_and_decay": GATES,
            "map": BASIS,
        },
        "unit": {
            "convolution": CONV._asdict(),
            "update": UPDATE._asdict(),
            "delta": DELTA._asdict(),
            "build": BUILD._asdict(),
            "apply": APPLY._asdict(),
            "subtract_and_merge": ENDPOINTS._asdict(),
        },
        "cases": [case(layout, edit) for layout in LAYOUTS for edit in EDITS],
        "minimum_gap": {
            left + "_vs_" + right: {
                str(r): {
                    **threshold(left, right, r),
                    "retained_terminal": threshold(left, right, r, True)["retained"],
                }
                for r in REPEATS
            }
            for left, right in comparisons
        },
        "scope": {
            "tokens": LENGTH,
            "intervals": "Half-open, cache at i precedes token i. Include any trailing gap.",
            "units": "One sequence. Count multiply and add separately, subtraction as addition. One convolution covers all packed channels.",
            "given": "Original layer-4 pass, packed projections, beta and exponential decay. Reuse original gap coefficients while available. Build each map once from three basis vectors.",
            "storage": "Logical retained inputs after preparation. Include prefix cache. Store no alias discounts across slots. Exclude live scratch, outputs, and temporary build inputs.",
            "shared": "Two groups of keys and final query. Four distinct value heads. Common window costs included. No answer caching across repairs.",
            "omitted": "Layers before 4, input and output projections, normalization, nonlinearities, final readout, data movement and original pass.",
            "threshold": "Strict savings for a single gap, per metric, null if impossible. Retained counts include endpoints. Terminal also counts final query.",
            "same_cost_for_direct": True,
            "measured_time_or_peak_memory": False,
        },
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
