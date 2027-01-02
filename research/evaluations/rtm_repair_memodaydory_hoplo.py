"""HOPLO. Certifying a revised action tree with partially observed receipts.

Only a mathematical completion variable is assigned to a missing sign.
Every such completion has positive support: the measurement channels have
strictly positive noise. No actual replay reads a counterfactual observation.
The decision complexity is for accessing individual archived signs in any
order, per history, with no error allowed. It is not a production latency.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_oarfins as o
import rtm_repair_memodaydory_ribbonray as r

SIGNS = (1, -1)


def depth(values):
    """Shannon expansion of a fully specified finite-valued truth table.

    If all outputs agree, no new bit is needed. Otherwise any deterministic
    procedure must ask a first bit. For each possible first bit the larger
    of the two optimal subtree depths is necessary and sufficient. Taking
    the best first bit attains the minimax depth.
    """
    size = len(values)
    if not size or size & (size - 1):
        raise ValueError("not a Boolean cube")

    @cache
    def solve(data):
        if len(set(data)) == 1:
            return 0
        best = len(data).bit_length() - 1
        for j in range(best):
            halves = [[], []]
            for i, value in enumerate(data):
                halves[(i >> j) & 1].append(value)
            left, right = map(tuple, halves)
            if left == right:
                return solve(left)
            first = solve(left)
            if first + 1 < best:
                best = min(best, 1 + max(first, solve(right)))
        return best

    return solve(tuple(values))


def histories(model):
    def visit(t, s, log, prob):
        a = r.choose(model, t, s)[0]
        for receipt, p, post in r.outcomes(model, t, s, a):
            history = log + (receipt,)
            if t + 1 == r.END:
                yield history, prob * p
            else:
                yield from visit(t + 1, r.step(model, post), history, prob * p)

    yield from visit(0, r.start(model), (), Q(1))


def possible(model, log):
    """Walk only requested branches. Missing flags refer to a prefix shared
    before the first newly required receipt. No posterior averaging.
    """

    def visit(t, state):
        a = r.choose(model, t, state)[0]
        known = log[t][:a]
        missing = len(known) < a
        states = set()
        for reply, _, post in r.outcomes(model, t, state, a):
            if reply[: len(known)] != known:
                continue
            if t + 1 == r.END:
                states.add(post)
            else:
                more, need = visit(t + 1, r.step(model, post))
                states.update(more)
                missing |= need
        return states, missing

    return visit(0, r.start(model))


def fill(log, signs):
    stream = iter(signs)
    complete = tuple(
        obs + tuple(next(stream) for _ in range(2 - len(obs))) for obs in log
    )
    if next(stream, None) is not None:
        raise ValueError("unused sign")
    return complete


def simulate(model, grid):
    """Check via a fully populated table, with unrequested cells masked."""
    state = r.start(model)
    for t, pair in enumerate(grid):
        req = r.choose(model, t, state)[0]
        reply = pair[:req]
        row = [q for q in r.outcomes(model, t, state, req) if q[0] == reply]
        (
            _,
            _,
            post,
        ) = row[0]
        if t + 1 < r.END:
            state = r.step(model, post)
    return post


def study(model):
    masses = Counter()
    paths = Counter()
    depths = Counter()
    examples = {}
    tables = 0
    for history, p in histories(model):

        def keep(key, p=p):
            masses[key] += p
            paths[key] += 1

        keep("total")
        start = o.first_x(history)
        if start is None:
            keep("no_x")
            continue
        keep("eligible")
        edited = o.toggle(history, start)
        reach, missing = possible(model, edited)
        n = sum(2 - len(obs) for obs in edited)
        cube = [simulate(model, fill(edited, s)) for s in product(SIGNS, repeat=n)]
        tables += len(cube)
        assert reach and set(cube) == reach
        bits = [r.answer(s) for s in cube]
        a, b = depth(bits), depth(cube)
        assert 0 <= a <= b <= n
        assert (a == 0) == (len(set(bits)) == 1)
        assert (b == 0) == (len(reach) == 1)
        depths[a, b] += p
        if not missing:
            assert b == 0
            key = "sufficient"
        else:
            keep("missing")
            if a == 0:
                keep("answer_certified_despite_missing")
            key = "ambiguous" if a else "answer_only" if b else "also_state"
        keep(key)
        if key not in examples:
            examples[key] = {
                "log": history,
                "edited": edited,
                "answers": sorted(set(bits)),
                "states": len(reach),
                "depths": [a, b],
                "probability": p,
            }
    assert masses["total"] == 1
    assert (
        sum(depths.values())
        == masses["eligible"]
        == masses["missing"] + masses["sufficient"]
    )
    assert (
        masses["missing"]
        == masses["answer_only"] + masses["also_state"] + masses["ambiguous"]
    )
    keys = (
        "total",
        "no_x",
        "eligible",
        "sufficient",
        "missing",
        "ambiguous",
        "answer_only",
        "also_state",
        "answer_certified_despite_missing",
    )
    return {
        "model": model._asdict(),
        "masses": {k: masses[k] for k in keys},
        "paths": {k: paths[k] for k in keys},
        "symbolic_completions": tables,
        "depth_mass": [[a, b, p] for (a, b), p in sorted(depths.items())],
        "mean_worst_given_x": [
            sum(k[i] * p for k, p in depths.items()) / masses["eligible"]
            for i in (0, 1)
        ]
        if masses["eligible"]
        else None,
        "examples": examples,
    }


def main():
    cases = [
        study(r.Model(kind, Q(11, 16), Q(2, 3), Q(15, 16), fee))
        for kind, fee in product(r.KINDS, (Q(1, 48), Q(1, 24)))
    ]
    print(
        json.dumps(
            {"cases": cases, "scope": __doc__, "proof": depth.__doc__},
            default=str,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
