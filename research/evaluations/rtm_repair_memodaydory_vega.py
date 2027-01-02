"""VEGA. Exact random access to already measured, ordered calibration bits."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_apogee as a
import rtm_repair_memodaydory_libration as l
import rtm_repair_memodaydory_nadir as n
import rtm_repair_memodaydory_zenith as z

UNKNOWN = -1
AMBIGUOUS = object()
ORDERS = ("optimal", "newest", "oldest")


class Cell(NamedTuple):
    mass: int
    answer: object
    cost: int
    query: int | None


def reveal(pattern, i, bit):
    return pattern[:i] + (bit,) + pattern[i + 1 :]


def compile_table(words, steps):
    """All ternary patterns, from complete words to the empty observation.

    The cost is total remaining reads weighted by unconditional integer
    word masses. Splitting any free position partitions all completions.
    """
    if steps < 1 or len(words) != 2**steps:
        raise ValueError("one row for every complete word required")
    table = {}
    patterns = product((UNKNOWN, 0, 1), repeat=steps)
    for state in sorted(patterns, key=lambda p: p.count(UNKNOWN)):
        free = [i for i, b in enumerate(state) if b == UNKNOWN]
        if not free:
            weight, answer = words[state]
            if weight <= 0 or answer is AMBIGUOUS:
                raise ValueError("positive masses and defined labels required")
            table[state] = Cell(weight, answer, 0, None)
            continue

        i = free[0]
        left = table[reveal(state, i, 0)]
        right = table[reveal(state, i, 1)]
        mass = left.mass + right.mass
        if left.answer is not AMBIGUOUS and left.answer == right.answer:
            table[state] = Cell(mass, left.answer, 0, None)
            continue

        # No query can stop now. Break exact cost ties by oldest index.
        best, index = min(
            (table[reveal(state, j, 0)].cost + table[reveal(state, j, 1)].cost, j)
            for j in free
        )
        table[state] = Cell(mass, AMBIGUOUS, mass + best, index)
    return table


def next_index(state, cell, order):
    if order == "optimal":
        return cell.query
    if order == "newest":
        return len(state) - 1 - state[::-1].index(UNKNOWN)
    if order == "oldest":
        return state.index(UNKNOWN)
    raise ValueError("invalid order")


def replay(words, table, steps, order):
    """Count reached patterns by following only queried bit values."""
    root = (UNKNOWN,) * steps
    decisions = {}
    leaves = set()
    depth_mass = [0] * (steps + 1)
    for word, (weight, label) in words.items():
        state = root
        depth = 0
        while table[state].answer is AMBIGUOUS:
            i = next_index(state, table[state], order)
            if state[i] != UNKNOWN or decisions.setdefault(state, i) != i:
                raise ArithmeticError("invalid access pattern")
            state = reveal(state, i, word[i])
            depth += 1
        if table[state].answer != label:
            raise ArithmeticError("incorrect early stop")
        leaves.add(state)
        depth_mass[depth] += weight
    total = table[root].mass
    cost = sum(k * v for k, v in enumerate(depth_mass))
    if sum(depth_mass) != total or len(leaves) != len(decisions) + 1:
        raise ArithmeticError("incomplete decision tree")
    if cost < table[root].cost or (order == "optimal" and cost != table[root].cost):
        raise ArithmeticError("decision tree does not match Bellman cost")
    return {
        "expected_reads": Q(cost, total),
        "worst_reads": max(k for k, v in enumerate(depth_mass) if v),
        "decision_nodes": len(decisions),
        "leaves": len(leaves),
        "first_read": decisions[root] + 1 if root in decisions else None,
        "read_probabilities": [Q(v, total) for v in depth_mass],
    }


def evaluate(words, steps):
    table = compile_table(words, steps)
    return {
        "outputs": len({label for _, label in words.values()}),
        "partial_states": len(table),
        "can_stop": sum(c.answer is not AMBIGUOUS for c in table.values()),
        **{order: replay(words, table, steps, order) for order in ORDERS},
    }


def targets(law, cuts):
    result = {name: {} for name in ("cause", "F", "both", "posterior")}
    for bits, u, d in law:
        q = Q(u, u + d)
        cause = u >= d
        policy = a.policy_id(cuts, q)
        for words, label in zip(
            result.values(), (cause, policy, (cause, policy), q), strict=True
        ):
            words[bits] = (u + d, label)
    return result


def study():
    cuts, pairs = a.compile_cuts()
    law = list(l.population(z.RATES, n.STEPS))
    if sum(u + d for _, u, d in law) != len(z.RATES) * 2 * n.SCALE**n.STEPS:
        raise ArithmeticError("incomplete calibration law")
    rows = [
        {"target": name, **evaluate(words, n.STEPS)}
        for name, words in targets(law, cuts).items()
    ]
    return {
        "study": "VEGA",
        "steps": n.STEPS,
        "rates": tuple(map(str, z.RATES)),
        "history_report_pairs": pairs,
        "common_calibration_cost": n.STEPS * n.COST,
        "rows": rows,
        "answers": "Uniform rate mixture. Cause MAP ties go to U. F preserves the entire vector of optimal plans, including both audit branches. Posterior means exact P(U).",
        "order": "Positions start at 1 for the oldest bit. Optimal minimizes expected reads with ties to the oldest index. Read probabilities start at depth zero.",
        "nodes": "Decision nodes are distinct reached querying patterns. Leaves are reached stopping patterns. Can stop counts all constant-answer patterns, including complete words.",
        "units": "One unit per read from the stored record. No new measurement. The common calibration cost was paid before lookup. No runtime or RSS estimate.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, separators=(",", ":")))
