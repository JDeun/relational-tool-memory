"""OARFINS. Correct a signed report without inventing a new observation.

The four receipt tuples contain (), (X,) or (X,Y), never an unbought value.
A fixed-action replay keeps every subsequent purchase. A replanned policy
may use a subset of a purchase from that same time. The first missing receipt
ends its reconstruction; no later answer can substitute for that receipt.
All masses are taken under the original, unedited policy tree.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product

SIGNS = (1, -1)
STATES = tuple(product(SIGNS, repeat=3))
N = 4


def normalized(weights):
    mass = sum(weights)
    return tuple(Q(w, mass) for w in weights)


def first_x(log):
    return next((t for t, receipt in enumerate(log) if receipt), None)


def toggle(log, t):
    if not log[t]:
        raise ValueError("no observed X at this time")
    x, *rest = log[t]
    return log[:t] + ((-x, *rest),) + log[t + 1 :]


def available(receipt, count):
    """Return only reports still requested, or None if the action is missing."""
    if count not in (0, 1, 2):
        raise ValueError("invalid purchase")
    return receipt[:count] if count <= len(receipt) else None


def direct(kind, log):
    """Integrate full hidden paths with the commands held fixed.

    U0 prior weights 5,3. Adjacent U signs agree with probability 7/8.
    X has conditional mean (7/8)(3/4)^2 U V = 63 U V / 128.
    Y has mean 9 V /16 and independent noise conditional on V.
    """
    weights = Counter()
    denominator = 8 * 4 * 8 ** (N - 1)
    for receipt in log:
        denominator *= (1, 256, 256 * 32)[len(receipt)]
    for v0, v1 in product(SIGNS, repeat=2):
        devices = (v0, v1)
        if kind == "single":
            prior = int(v0 > 0) + int(v1 > 0)
        elif kind == "common":
            prior = 0 if v0 != v1 else 3 if v0 > 0 else 1
        else:
            raise ValueError("device prior")
        if not prior:
            continue
        for u in product(SIGNS, repeat=N):
            mass = prior * (5 if u[0] > 0 else 3)
            for t, receipt in enumerate(log):
                if t:
                    mass *= 7 if u[t] == u[t - 1] else 1
                v = devices[t % 2]
                if receipt:
                    mass *= 128 + 63 * u[t] * v * receipt[0]
                if len(receipt) == 2:
                    mass *= 16 + 9 * v * receipt[1]
            weights[u[-1], v0, v1] += mass
    final = tuple(weights[h] for h in STATES)
    prediction = (
        1 if sum(w * u for w, (u, _, _) in zip(final, STATES, strict=True)) >= 0 else -1
    )
    return normalized(final), prediction, Q(sum(final), denominator)


def variation(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2


def audit(r, model):
    @cache
    def action(t, state):
        return r.choose(model, t, state)[0]

    @cache
    def branches(t, state, count):
        outcomes = tuple(r.outcomes(model, t, state, count))
        if sum(prob for _, prob, _ in outcomes) != 1 or any(
            len(reply) != count for reply, _, _ in outcomes
        ):
            raise ArithmeticError("purchase outcomes")
        return outcomes

    def apply(t, state, receipt):
        for reply, _, post in branches(t, state, len(receipt)):
            if reply == receipt:
                return post
        raise ArithmeticError("impossible recorded receipt")

    def actual(t, state, log, before, mass):
        count = action(t, state)
        for reply, prob, post in branches(t, state, count):
            path = log + (reply,)
            prefix = before + (state,)
            if t + 1 == N:
                yield path, prefix, post, mass * prob
            else:
                yield from actual(t + 1, r.step(model, post), path, prefix, mass * prob)

    def replay(log, t0, state):
        for t in range(t0, N):
            state = apply(t, state, log[t])
            if t + 1 < N:
                state = r.step(model, state)
        return state

    def replan(log):
        state = r.start(model)
        actions = []
        for t, receipt in enumerate(log):
            wanted = action(t, state)
            actions.append(wanted)
            paid = available(receipt, wanted)
            if paid is None:
                return tuple(actions), None
            state = apply(t, state, paid)
            if t + 1 < N:
                state = r.step(model, state)
        return tuple(actions), state

    paths = Counter()
    masses = Counter()
    examples = {}
    first = [Q() for _ in range(N)]
    missing = [Q() for _ in range(N)]
    checks = Counter()
    tv = Q()

    for history, prefix, original, prob in actual(0, r.start(model), (), (), Q(1)):

        def add(key, prob=prob):
            paths[key] += 1
            masses[key] += prob

        add("total")
        truth, guess, likelihood = direct(model.kind, history)
        if (
            normalized(original) != truth
            or guess != r.answer(original)
            or likelihood != prob
        ):
            raise ArithmeticError("original trajectory")
        checks["original"] += 1
        t0 = first_x(history)
        if t0 is None:
            add("no_X")
            continue
        add("eligible")
        first[t0] += prob
        log = history
        corrected = None
        for phase in ("correct", "undo", "redo"):
            log = toggle(log, t0)
            state = replay(log, t0, prefix[t0])
            law, answer, _ = direct(model.kind, log)
            if normalized(state) != law or r.answer(state) != answer:
                raise ArithmeticError("fixed-action posterior or prediction")
            if phase == "correct":
                corrected = state
            if phase == "undo" and (
                log != history or normalized(state) != truth or answer != guess
            ):
                raise ArithmeticError("withdrawal")
            if phase == "redo" and (
                normalized(state) != normalized(corrected)
                or answer != r.answer(corrected)
            ):
                raise ArithmeticError("reapplication")
            checks[phase] += 1
        if truth != law:
            add("posterior_changed")
        if answer != guess:
            add("final_answer_changed")
        tv += prob * variation(truth, law)
        commands = tuple(map(len, history))
        desired, reconstructed = replan(log)
        if desired != commands:
            add("different_action")
        else:
            add("same_actions")
            if reconstructed is None or normalized(reconstructed) != law:
                raise ArithmeticError("identical actions did not reproduce posterior")
        if reconstructed is None:
            key = "missing_report"
            missing[len(desired) - 1] += prob
        else:
            add("reconstructible")
            key = "strict_subset" if commands != desired else "unchanged"
            if commands != desired:
                shortened = tuple(
                    receipt[:c] for receipt, c in zip(log, desired, strict=True)
                )
                post, pick, _ = direct(model.kind, shortened)
                if normalized(reconstructed) != post or r.answer(reconstructed) != pick:
                    raise ArithmeticError("subset replay")
        add(key)
        if key not in examples:
            examples[key] = {
                "actual": history,
                "edited": log,
                "first_X_index": t0,
                "original_commands": commands,
                "replanned_commands_until_blocked": desired,
                "original_prediction": guess,
                "fixed_action_prediction": answer,
                "replanned_prediction": None
                if reconstructed is None
                else r.answer(reconstructed),
                "original_probability": prob,
            }
    labels = (
        "total",
        "no_X",
        "eligible",
        "posterior_changed",
        "final_answer_changed",
        "different_action",
        "same_actions",
        "missing_report",
        "reconstructible",
        "strict_subset",
    )
    for summary in (paths, masses):
        if (
            summary["total"] != summary["eligible"] + summary["no_X"]
            or summary["eligible"]
            != summary["reconstructible"] + summary["missing_report"]
            or summary["different_action"]
            != summary["strict_subset"] + summary["missing_report"]
            or summary["reconstructible"]
            != summary["same_actions"] + summary["strict_subset"]
        ):
            raise ArithmeticError("path partition")
    if (
        masses["total"] != 1
        or sum(first) != masses["eligible"]
        or sum(missing) != masses["missing_report"]
    ):
        raise ArithmeticError("original probability mass")
    eligible = masses["eligible"]
    return {
        "kind": model.kind,
        "cost": model.cost,
        "path_counts": {k: paths[k] for k in labels},
        "probability": {k: masses[k] for k in labels},
        "given_first_X": {k: masses[k] / eligible for k in labels[3:]}
        if eligible
        else None,
        "first_X_by_time": first,
        "missing_by_time": missing,
        "mean_posterior_tv_given_first_X": tv / eligible if eligible else None,
        "verified": {
            phase: checks[phase] for phase in ("original", "correct", "undo", "redo")
        },
        "examples": examples,
    }


def study():
    import rtm_repair_memodaydory_ribbonray as r

    return {
        "cases": [
            audit(r, r.Model(kind, Q(5, 8), Q(3, 4), Q(7, 8), price))
            for kind, price in product(("single", "common"), (Q(1, 32), Q(1, 16)))
        ],
        "scope": __doc__,
        "note": "First X means earliest purchased X. No-X paths are outside both correction and replanning comparisons. Given-first-X fractions are null if none were bought. Reconstructible includes unchanged actions and strict subsets. Missing report is the first unfulfilled request. Sign changes are not accuracy gains.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
