"""FERNBIRD. Intervention planning with a copied or independent report."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
from typing import NamedTuple

HYP = tuple(product(range(2), repeat=3))
INPUTS = ("00", "10", "01", "11")
ACTIONS = tuple((x, pair) for x in INPUTS for pair in (False, True))
BASE = ACTIONS[0]
PRIOR = (1,) * 8
METRICS = ("hits", "cost", "hypothesis", "source", "sign", "copy")
OPTIONS = {
    "adaptive": ACTIONS,
    "fixed": ACTIONS,
    "only00": ACTIONS[:2],
    "onlyY": ACTIONS[::2],
    "none": (),
}


@cache
def likelihood(p, action):
    """Columns are hypotheses. Outcome code 2Y+Z for a pair, Y otherwise."""
    x, pair = action
    rows = [[0] * 8 for _ in range(4 if pair else 2)]
    for i, (source, sign, copy) in enumerate(HYP):
        clean = int(x[source]) ^ sign
        for u, v in product(range(2), repeat=2):
            y = clean ^ u
            z = y if copy else clean ^ v
            rows[2 * y + z if pair else y][i] += (p if u else 8 - p) * (
                p if v else 8 - p
            )
    if any(sum(col) != 64 for col in zip(*rows, strict=True)):
        raise ArithmeticError("invalid likelihood")
    return tuple(map(tuple, rows))


def update(p, w, action, report):
    return tuple(v * l for v, l in zip(w, likelihood(p, action)[report], strict=True))


def normalize(w):
    return tuple(Q(x, sum(w)) for x in w)


def direct(p, events):
    terms = [likelihood(p, a)[y] for a, y in events]
    return normalize(tuple(prod(t[i] for t in terms) for i in range(8)))


@cache
def predict(p, w):
    hits = 0
    answers = []
    for x in INPUTS:
        rows = likelihood(p, (x, True))
        mass = [sum(v * l for v, l in zip(w, row, strict=True)) for row in rows]
        for z in (0, 1):
            hits += max(mass[z], mass[z + 2])
            answers.append(int(mass[z + 2] > mass[z]))
    return hits, tuple(answers)


def terminal(p, w, depth):
    # A uniform query over four inputs costs a factor of four, followed
    # by 64 units of report probability. Pad unused steps with unit mass.
    modes = []
    for j in range(3):
        yes = sum(v for v, h in zip(w, HYP, strict=True) if h[j])
        modes.append(max(yes, sum(w) - yes))
    values = (predict(p, w)[0], 0, *(256 * x for x in (max(w), *modes)))
    return tuple(v * 64**depth for v in values)


class Plan(NamedTuple):
    stats: tuple
    sequence: tuple

    @property
    def value(self):
        return self.stats[0] - self.stats[1]


def combine(w, action, depth, children):
    values = list(map(sum, zip(*children, strict=True)))
    values[1] += sum(w) * 4 * (1 + action[1]) * 64**depth
    return tuple(values)


@cache
def search(p, w, depth, kind):
    best = Plan(terminal(p, w, depth), ())
    if not depth:
        return best
    for action in OPTIONS[kind]:
        branches = [update(p, w, action, y) for y in range(len(likelihood(p, action)))]
        # Fixed plans must use the same second action for every reply.
        tails = (None, *ACTIONS) if kind == "fixed" and depth == 2 else (None,)
        for tail in tails:
            if tail is None:
                children = [
                    search(p, b, depth - 1, "none" if kind == "fixed" else kind).stats
                    for b in branches
                ]
            else:
                children = [
                    combine(
                        b,
                        tail,
                        1,
                        [
                            terminal(p, update(p, b, tail, y), 0)
                            for y in range(len(likelihood(p, tail)))
                        ],
                    )
                    for b in branches
                ]
            option = Plan(
                combine(w, action, depth, children),
                (action,) if tail is None else (action, tail),
            )
            if option.value > best.value:
                best = option
    return best


def leaves(p, w, depth, events):
    plan = search(p, w, depth, "adaptive")
    if not plan.sequence:
        yield w, events
        return
    action = plan.sequence[0]
    for y in range(len(likelihood(p, action))):
        nxt = update(p, w, action, y)
        if sum(nxt):
            yield from leaves(p, nxt, depth - 1, (*events, (action, y)))


class Memory:
    """Rebuild each edited tool's posterior from its own immutable event list."""

    def __init__(self, p):
        self.p = p
        self.tools = {}

    def set(self, key, events):
        w = normalize(PRIOR)
        for i, (action, y) in enumerate(events):
            w = normalize(update(self.p, w, action, y))
            if w != direct(self.p, events[: i + 1]):
                raise ArithmeticError("sequential and direct updates disagree")
        self.tools[key] = (events, w, predict(self.p, w)[1])
        return self.tools[key]

    def correct(self, key):
        events = self.tools[key][0]
        action, y = events[0]
        if action != BASE:
            raise ValueError("expected baseline first")
        return self.set(key, ((action, 1 - y), *events[1:]))


def restore(p, events, w, checks=None):
    memory = Memory(p)
    other = memory.set("other", ((BASE, 1),))
    old = memory.set("target", events)
    new = memory.correct("target")
    undo = memory.correct("target")
    again = memory.correct("target")
    proof = {
        "directMatch": old[1] == normalize(w) and new[1] == direct(p, new[0]),
        "undo": old == undo,
        "reapply": new == again,
        "otherPreserved": memory.tools["other"] == other,
        "reportsPreserved": new[0][1:] == events[1:],
    }
    if checks is not None:
        for key, value in proof.items():
            checks[key] = checks.get(key, True) and value
    if not all(proof.values()):
        raise ArithmeticError("history replay mismatch")
    return old[1] != new[1], old[2] != new[2]


def indistinguishable(p, actions):
    signatures = list(
        zip(*(row for a in actions for row in likelihood(p, a)), strict=True)
    )
    return [
        (i, j) for j in range(8) for i in range(j) if signatures[i] == signatures[j]
    ]


def metrics(stats, den):
    values = dict(zip(METRICS, (Q(x, den) for x in stats), strict=True))
    values["net"] = values["hits"] - values["cost"]
    return values


def condition(p):
    scores = {k: [] for k in OPTIONS}
    choices = {}
    checks = {}
    count = state = changed = total = mass = 0
    for ys in product((0, 1), repeat=2):
        events = tuple((BASE, y) for y in ys)
        w = update(p, update(p, PRIOR, *events[0]), *events[1])
        decisions = {}
        for kind in OPTIONS:
            plan = search(p, w, 2, kind)
            decisions[kind] = plan.sequence
            scores[kind].append(plan.stats)
        choices["".join(map(str, ys))] = decisions
        for end, history in leaves(p, w, 2, events):
            a, b = restore(p, history, end, checks)
            weight = sum(end) * 64 ** (4 - len(history))
            count += 1
            state += a
            changed += b
            total += weight
            mass += weight * b
    den = 8 * 64**4
    if total != den:
        raise ArithmeticError("missing policy leaves")
    arms = {
        k: metrics(map(sum, zip(*stats, strict=True)), 256 * den)
        for k, stats in scores.items()
    }
    oracle = [terminal(p, tuple(int(i == j) for i in range(8)), 0) for j in range(8)]
    arms["oracle"] = metrics(map(sum, zip(*oracle, strict=True)), 256 * 8)
    if (
        not arms["oracle"]["net"]
        >= arms["adaptive"]["net"]
        >= max(arms[k]["net"] for k in OPTIONS)
    ):
        raise ArithmeticError("inconsistent policy bounds")
    pairs = {
        k: indistinguishable(p, acts)
        for k, acts in {
            "baselineY": (BASE,),
            "usualY": (BASE, ACTIONS[6]),
            "usualPair": (*ACTIONS[:2], *ACTIONS[6:]),
            "anyY": ACTIONS[::2],
            "anyPair": ACTIONS,
        }.items()
    }
    return {
        "p": Q(p, 8),
        "arms": arms,
        "firstPlans": choices,
        "indistinguishable": pairs,
        "restore": {
            "leaves": count,
            "posteriorChanges": state,
            "predictionChanges": changed,
            "probabilityAnyPredictionChange": Q(mass, den),
            **checks,
        },
    }


def study():
    rows = [condition(p) for p in (1, 2, 3)]
    return {
        "summary": [
            {
                "p": r["p"],
                "arms": r["arms"],
                "restore": r["restore"],
                "pairs": {k: len(v) for k, v in r["indistinguishable"].items()},
            }
            for r in rows
        ],
        "details": rows,
        "hypotheses": HYP,
        "note": "Hypothesis indices encode source, inversion and copying. A true action flag requests Y and Z. Empty plan skips. Only fixed lists any second action. Identification uses posterior modes before the future query. Correction keeps subsequent actions and reports.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
