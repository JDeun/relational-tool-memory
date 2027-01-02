"""PRISM. Exact arithmetic and declared storage for two adaptive rank-one additions."""

import json
from fractions import Fraction as Q
from itertools import product

SHAPES = ((3, 2), (32, 32), (128, 128))
REQUESTS = (1, 2, 4, 8, 16)
PLANS = tuple("".join(x) for x in product("MPC", repeat=2))


def costs(m, n, plan, distinct):
    """One first read and distinct reads of the second state.

    M sweeps columns, keeping one scaled right component in a temporary.
    C keeps all n scaled components. Scaling the left instead costs at
    least as much for n <= m. P multiplies the scalar after the dot.
    The baseline matrix read is common even when the matrix is updated.
    """
    if not 1 <= n <= m or distinct < 1 or plan not in PLANS:
        raise ValueError("invalid dimensions, number of reads or plan")
    init = {"M": n + m * n, "P": 0, "C": n}
    read = {"M": 0, "P": m + 1 + n, "C": m + n}
    first, second = plan
    writes = init[first] + init[second]
    reads = (distinct + 1) * read[first] + distinct * read[second]
    # Roll back update two. An isolated working matrix can be dropped.
    # With two matrix writes, subtract update two to keep update one.
    undo = init["M"] if plan == "MM" else 0
    return {
        "mul": writes + reads,
        "write_mul": writes,
        "read_mul": reads,
        "slots": m * n * int("M" in plan) + n * plan.count("C"),
        "undo2_redo2_mul": undo + init[second],
    }


def frontier(plans):
    def dominates(x, y):
        return (
            x["mul"] <= y["mul"]
            and x["slots"] <= y["slots"]
            and (x["mul"], x["slots"]) != (y["mul"], y["slots"])
        )

    return [
        key
        for key, y in plans.items()
        if not any(dominates(x, y) for x in plans.values())
    ]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


class State:
    """S and the two amplitudes use a common denominator. All else is integral."""

    def __init__(self, base):
        self.base = base
        self.working = None
        self.pending = []
        self.mul = 0

    def matrix_add(self, a, u, v):
        if self.working is None:
            self.working = [list(row) for row in self.base]
        for j, y in enumerate(v):
            t = a * y
            self.mul += 1
            for row, x in zip(self.working, u, strict=True):
                row[j] += t * x
                self.mul += 1

    def push(self, mode, a, u, v):
        scaled = ()
        if mode == "M":
            self.matrix_add(a, u, v)
        elif mode == "C":
            scaled = tuple(a * x for x in v)
            self.mul += len(scaled)
        elif mode != "P":
            raise ValueError("unknown update")
        self.pending.append((mode, a, u, v, scaled))

    def pop(self):
        mode, a, u, v, _ = self.pending.pop()
        if mode == "M":
            if any(t[0] == "M" for t in self.pending):
                self.matrix_add(-a, u, v)
            else:
                self.working = None

    def slots(self):
        # Only persistent extra scalar values, excluding pointers to common inputs.
        return (sum(map(len, self.working)) if self.working is not None else 0) + sum(
            len(t[-1]) for t in self.pending
        )

    def read(self, query):
        matrix = self.base if self.working is None else self.working
        y = [dot(query, col) for col in zip(*matrix, strict=True)]
        for mode, a, u, v, scaled in self.pending:
            if mode == "M":
                continue
            t = dot(query, u)
            self.mul += len(query)
            if mode == "P":
                t *= a
                self.mul += 1
            for j, x in enumerate(scaled or v):
                y[j] += t * x
                self.mul += 1
        return tuple(y)


def inputs(m, n):
    # S is scaled by D so that both rank-one coefficients have integer
    # numerators. The arbitrary fixed vectors are not sparsity benchmarks.
    unit = (1 << 16) * m * n
    scale = 8 * unit
    base = tuple(
        tuple(scale * (2 + (13 * i + 17 * j + i * j) % 23) for j in range(n))
        for i in range(m)
    )
    u = tuple(2 + (7 * i + 3) % 13 for i in range(m))
    v = tuple(3 + (11 * j + 5) % 17 for j in range(n))
    w = tuple(3 + (11 * i + 1) % 19 for i in range(m))
    z = tuple(2 + (7 * j + 2) % 11 for j in range(n))
    return unit, scale, base, (3 * unit, u, v), (w, z)


def followup(first, unit):
    # With y = first / (8*unit), the second amplitude is 1/4 + sum(y)/unit.
    extra, rem = divmod(sum(first), unit)
    if rem:
        raise ArithmeticError("non-integral common numerator")
    return 2 * unit + extra


def execute(plan, m, n, distinct):
    unit, scale, base, update, (w, z) = inputs(m, n)
    state = State(base)
    initial = tuple(i + 2 for i in range(m))
    state.push(plan[0], *update)
    first = state.read(initial)
    a2 = followup(first, unit)
    state.push(plan[1], a2, w, z)
    # The first coordinate stays fixed, the second changes with k.
    queries = [
        tuple(3 + (i * (k + 1) + i * i) % 31 for i in range(m)) for k in range(distinct)
    ]
    if len(set(queries)) != distinct:
        raise ArithmeticError("duplicate followup")
    responses = tuple(state.read(q) for q in queries)
    budget = costs(m, n, plan, distinct)
    if (state.mul, state.slots()) != (budget["mul"], budget["slots"]):
        raise ArithmeticError("count disagrees with schedule")
    before = state.mul
    state.pop()
    undo = state.mul - before
    if state.read(initial) != first:
        raise ArithmeticError("first read not restored")
    before = state.mul
    state.push(plan[1], followup(first, unit), w, z)
    if undo + state.mul - before != budget["undo2_redo2_mul"]:
        raise ArithmeticError("revision cost mismatch")
    if tuple(state.read(q) for q in queries) != responses:
        raise ArithmeticError("reapplication mismatch")
    state.pop()
    state.pop()
    if state.slots() or state.working is not None or state.base != inputs(m, n)[2]:
        raise ArithmeticError("immutable input changed")
    return (first, a2, responses, scale)


def study():
    rows = []
    for m, n in SHAPES:
        # One reusable answer for identical queries. The reference compares
        # the entire exact output vectors before reporting only their sums.
        for distinct in REQUESTS:
            reference = execute("MM", m, n, distinct)
            for plan in PLANS:
                if plan != "MM" and execute(plan, m, n, distinct) != reference:
                    raise ArithmeticError("projection mismatch")
            first, a2, responses, scale = reference
            budgets = {plan: costs(m, n, plan, distinct) for plan in PLANS}
            requests = [distinct] if distinct != 1 else REQUESTS
            for count in requests:
                reused = count > distinct
                answers = responses * count if reused else responses
                rows.append(
                    {
                        "m": m,
                        "n": n,
                        "queries": count,
                        "distinct": distinct,
                        "reused": reused,
                        "shared_answer_slots": n if reused else 0,
                        "first_sum": Q(sum(first), scale),
                        "amplitude2": Q(a2, scale),
                        "response_sum": Q(sum(map(sum, answers)), scale),
                        "plans": budgets,
                        "frontier": frontier(budgets),
                    }
                )
    return {
        "study": "PRISM",
        "plans": "One letter per update. M adds to a shared mutable copy of immutable S. P projects per query. C projects with a cached scaled right vector.",
        "units": "Extra scalar multiplications for updates plus reads. Excludes the shared matrix read, amplitude generation, additions, copies and addressing. Revision work is separate and excludes checking the answers.",
        "slots": "Persistent additional scalar slots at the second state. Common immutable inputs, original S, outputs, control metadata and transient workspace are excluded. Repeated queries share a common answer buffer on every path.",
        "scope": "Frontier among nine listed schedules, not a universal optimum. No timing or RSS inference.",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
