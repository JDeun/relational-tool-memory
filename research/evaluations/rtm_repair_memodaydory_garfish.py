"""GARFISH. Correct the recorded measurement without rewriting its command."""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product

RATES = ({"A": 7, "B": 3}, {"A": 5, "B": 1})
IDENTITY = (1, 0, 0, 1)


def choose(p):
    return "A" if p >= F(1, 2) else "B"


def replay(bits, commands=None, prior=F(1, 2)):
    """p is the probability of environment 0 before the next action."""
    if commands is not None and len(commands) != len(bits):
        raise ValueError("missing command")
    p = prior
    history = [p]
    actions = []
    for i, bit in enumerate(bits):
        if bit not in (0, 1):
            raise ValueError("binary observation required")
        action = choose(p) if commands is None else commands[i]
        actions.append(action)
        a, b = (F(row[action], 8) for row in RATES)
        if not bit:
            a, b = 1 - a, 1 - b
        post = p * a / (p * a + (1 - p) * b)
        p = F(15, 16) * post + F(1, 16) * (1 - post)
        history.append(p)
    return tuple(actions), tuple(history)


def leaf(action, bit):
    """128 times the transition matrix times the diagonal likelihood."""
    a, b = (row[action] for row in RATES)
    if not bit:
        a, b = 8 - a, 8 - b
    return 15 * a, b, a, 15 * b


def then(left, right):
    """Chronological composition on column vectors, hence right @ left."""
    a, b, c, d = left
    e, f, g, h = right
    return e * a + f * c, e * b + f * d, g * a + h * c, g * b + h * d


class Intervals:
    def __init__(self, commands, bits):
        if not bits or len(commands) != len(bits):
            raise ValueError("nonempty matched ledger required")
        self.commands = tuple(commands)
        self.width = 1 << (len(bits) - 1).bit_length()
        self.nodes = [None] + [IDENTITY] * (2 * self.width - 1)
        self.products = self.leaves = 0
        for i, bit in enumerate(bits):
            self.nodes[self.width + i] = leaf(self.commands[i], bit)
            self.leaves += 1
        for i in reversed(range(1, self.width)):
            self.combine(i)

    def combine(self, i):
        self.nodes[i] = then(self.nodes[2 * i], self.nodes[2 * i + 1])
        self.products += 1

    def replace(self, index, bit):
        if not 0 <= index < len(self.commands) or bit not in (0, 1):
            raise ValueError("invalid edit")
        i = self.width + index
        self.nodes[i] = leaf(self.commands[index], bit)
        self.leaves += 1
        while i > 1:
            i //= 2
            self.combine(i)

    def belief(self):
        a, b, c, d = self.nodes[1]
        return F(a + b, a + b + c + d)


def edit(bits, index, commands, history):
    # Each case is independent. Original and revised snapshots are retained
    # only by the verifier, not used to restore the working tree.
    tree = Intervals(commands, bits)
    original = tuple(tree.nodes)
    if tree.belief() != history[-1]:
        raise ArithmeticError("initial state")
    changed = list(bits)
    changed[index] ^= 1
    bad_commands, bad = replay(changed)
    work = Counter(
        build_products=tree.products,
        build_leaves=tree.leaves,
        wrong_replay_steps=len(bad) - 1,
    )
    for tag, sequence in (
        ("correct", changed),
        ("withdraw", bits),
        ("reapply", changed),
    ):
        before = tree.products, tree.leaves
        tree.replace(index, sequence[index])
        work[tag + "_products"] = tree.products - before[0]
        work[tag + "_leaves"] = tree.leaves - before[1]
        _, full = replay(sequence, commands)
        _, suffix = replay(sequence[index:], commands[index:], history[index])
        work[tag + "_full_steps"] = len(full) - 1
        work[tag + "_suffix_steps"] = len(suffix) - 1
        if full[index:] != suffix or tree.belief() != full[-1]:
            raise ArithmeticError(tag)
        if tag == "correct":
            corrected = tuple(tree.nodes)
        elif tag == "withdraw" and tuple(tree.nodes) != original:
            raise ArithmeticError("withdrawal")
        elif tag == "reapply" and tuple(tree.nodes) != corrected:
            raise ArithmeticError("reapplication")
    if bad_commands[: index + 1] != tuple(commands[: index + 1]):
        raise ArithmeticError("action precedes its observation")
    proper = tree.belief()
    if bad_commands == tuple(commands) and bad[-1] != proper:
        raise ArithmeticError("same commands should give the same belief")
    return {
        "commands": "".join(commands),
        "wrong_commands": "".join(bad_commands),
        "bits": "".join(map(str, bits)),
        "corrected_bits": "".join(map(str, changed)),
        "index": index,
        "proper": str(proper),
        "wrong": str(bad[-1]),
        "gap": str(abs(proper - bad[-1])),
        "proper_next": choose(proper),
        "wrong_next": choose(bad[-1]),
        "next_changed": choose(proper) != choose(bad[-1]),
        "stored": len(tree.nodes) - 1,
    }, work


def audit(length):
    if length < 1:
        raise ValueError("empty stream")
    counts = Counter()
    work = Counter()
    positions = [Counter() for _ in range(length)]
    largest = None
    for bits in product((0, 1), repeat=length):
        actions, history = replay(bits)
        for i in range(length):
            case, cost = edit(bits, i, actions, history)
            work.update(cost)
            delta = F(case["gap"])
            if largest is None or delta > F(largest["gap"]):
                largest = case
            diff = sum(
                x != y
                for x, y in zip(case["commands"], case["wrong_commands"], strict=True)
            )
            row = {
                "cases": 1,
                "commands_changed": int(diff > 0),
                "mismatched_events": diff,
                "belief_changed": int(delta > 0),
                "next_changed": int(case["next_changed"]),
                "exact_restorations": 1,
            }
            counts.update(row)
            positions[i].update(row)
    return {
        "counts": counts,
        "by_zero_based_index": positions,
        "max_gap_case": largest,
        "work": work,
        "matrix_slots": largest["stored"],
        "identity_padding": (largest["stored"] + 1) // 2 - length,
        "cached_prefix_beliefs_including_initial_and_final": length + 1,
        "response_numerators_over_eight": RATES,
        "note": "Equal-weight cases, not frequencies. Probabilities refer to environment 0 after transition. Wrong replay reassigns old observations to newly chosen commands. Tree built independently per case. Counts separate 2x2 products, leaf builds, sequential full steps and steps with a cached prefix. Storage is logical matrix slots in one tree including padding, excluding ledger, prefix cache, verifier snapshots and integer bit widths.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(6), sort_keys=True, allow_nan=False, separators=(",", ":")))
