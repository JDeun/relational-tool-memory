"""KINGFISH. Choose a noisy direction and two sign rules for known questions."""

import json
from collections import Counter
from itertools import combinations, product
from math import asin, fsum, pi, sqrt
from typing import NamedTuple

TOL = 1e-12
NOISE = (0.25, 1.0, 4.0)
COSTS = (0.0, 1 / 32)
SIGNS = (1, -1)
ANSWERS = ("+", "-", "z", "-z")
QUESTIONS = tuple(
    q for q in product((-1, 0, 1), repeat=3) if next((v for v in q if v), 0) == 1
)
AXES = tuple(tuple(int(i == j) for i in range(3)) for j in range(3))
PAIRS = tuple(
    (
        f"e{i + 1}{'+' if s == 1 else '-'}e{j + 1}",
        tuple(int(k == i) + s * int(k == j) for k in range(3)),
    )
    for i, j in combinations(range(3), 2)
    for s in SIGNS
)
ACTIONS = (("stop", None), *((f"e{i + 1}", v) for i, v in enumerate(AXES)), *PAIRS)
NAMES = tuple(name for name, _ in ACTIONS)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def moment(q, a, noise=0):
    """E[sign(T_q) sign(T_a + noise)] with both directions unit normalized."""
    if a is None:
        return 0.0
    rho = dot(q, a) / sqrt(dot(q, q) * dot(a, a) * (1 + noise))
    return 2 * asin(rho) / pi


class Outcome(NamedTuple):
    rules: tuple
    pair: float
    individual: float


def outcomes(c, u, v, observed):
    """c=E[XY], u=E[XZ], v=E[YZ] for three centered Gaussian signs.

    R_i = s_i Z^d_i. In 4*P(both correct), the cross term
    E[XY R_1 R_2] vanishes when d_1 differs from d_2 by central symmetry.
    """
    signs = tuple(product(SIGNS, repeat=3))
    masses = tuple((1 + x * y * c + x * z * u + y * z * v) / 8 for x, y, z in signs)
    if min(masses) < -TOL or abs(fsum(masses) - 1) > TOL:
        raise ArithmeticError("invalid Gaussian sign law")
    n = 4 if observed else 2
    values = []
    for i, j in product(range(n), repeat=2):
        s, t = SIGNS[i % 2], SIGNS[j % 2]
        d, e = i // 2, j // 2
        linear = s * d * u + t * e * v
        pair = (1 + linear + s * t * (d == e) * c) / 4
        individual = 1 + linear / 2
        # Verify both expectations against the eight orthants. Z is unused
        # (a dummy independent sign) on the stop branch.
        check_pair = check_individual = 0.0
        for (x, y, z), p in zip(signs, masses, strict=True):
            a = x == s * (z if d else 1)
            b = y == t * (z if e else 1)
            check_pair += p * (a and b)
            check_individual += p * (a + b)
        if max(abs(pair - check_pair), abs(individual - check_individual)) > TOL:
            raise ArithmeticError("orthant sum mismatch")
        values.append(Outcome((ANSWERS[i], ANSWERS[j]), pair, individual))
    return values


def best(values):
    peak = max(values)
    return tuple(i for i, v in enumerate(values) if peak - v <= TOL)


def gap(a, b):
    if b > a + TOL:
        raise ArithmeticError("nonoptimal reference")
    return a - b if a - b > TOL else 0.0


class Frontier(NamedTuple):
    joint: tuple
    marginal: tuple
    pair: float
    individual: float
    chosen_loss: float
    unavoidable_loss: float


def optimize(values):
    pairs = [v.pair for v in values]
    sums = [v.individual for v in values]
    joint = tuple(values[i] for i in best(pairs))
    marginal = tuple(values[i] for i in best(sums))
    top = max(pairs)
    return Frontier(
        joint,
        marginal,
        top,
        max(sums),
        gap(top, marginal[0].pair),
        gap(top, max(v.pair for v in marginal)),
    )


def table(questions, noise):
    x, y = questions
    c = moment(x, y)
    return tuple(
        optimize(outcomes(c, moment(x, a, noise), moment(y, a, noise), a is not None))
        for _, a in ACTIONS
    )


class Comparison(NamedTuple):
    questions: tuple
    joint: tuple
    marginal: tuple
    action_loss: float
    policy_loss: float
    robust_policy_loss: float
    net_joint: tuple
    net_marginal: tuple


def compare(questions, arms, fee):
    # Charge once per observation, not once per answer.
    pair = tuple(a.pair - (fee if i else 0) for i, a in enumerate(arms))
    sums = tuple(a.individual - (fee if i else 0) for i, a in enumerate(arms))
    joint, marginal = best(pair), best(sums)
    top = max(pair)
    j = marginal[0]
    policy_loss = gap(top, arms[j].marginal[0].pair - (fee if j else 0))
    robust = max(v.pair - (fee if i else 0) for i in marginal for v in arms[i].marginal)
    return Comparison(
        questions,
        joint,
        marginal,
        gap(top, pair[j]),
        policy_loss,
        gap(top, robust),
        pair,
        sums,
    )


def witness(q, idx, arm):
    return {
        "questions": q,
        "action": NAMES[idx],
        "joint_rules": [v.rules for v in arm.joint],
        "individual_rules": [v.rules for v in arm.marginal],
        "joint_hit": arm.pair,
        "joint_hit_individual_choice": arm.marginal[0].pair,
        "joint_hit_best_individual_tie": max(v.pair for v in arm.marginal),
        "chosen_loss": arm.chosen_loss,
        "unavoidable_loss": arm.unavoidable_loss,
    }


def same_action(tables):
    # A fee cancels when comparing two answers under the same action.
    rows = [(q, i, arm) for q, arms in tables.items() for i, arm in enumerate(arms)]
    strict = [r for r in rows if r[2].unavoidable_loss > 0]
    return {
        "action_question_cases": len(rows),
        "loss_with_first_tie": sum(r[2].chosen_loss > 0 for r in rows),
        "disjoint_answer_sets": len(strict),
        "question_pairs_with_disjoint_answers": len({q for q, _, _ in strict}),
        "max_loss": witness(*max(rows, key=lambda r: r[2].chosen_loss)),
        "max_unavoidable_loss": witness(
            *max(strict, key=lambda r: r[2].unavoidable_loss)
        )
        if strict
        else None,
    }


def describe(case, tables):
    i, j = case.joint[0], case.marginal[0]
    return {
        "questions": case.questions,
        "joint_actions": [NAMES[k] for k in case.joint],
        "individual_actions": [NAMES[k] for k in case.marginal],
        "joint_net": case.net_joint[i],
        "individual_net": case.net_marginal[j],
        "joint_net_loss_action_only": case.action_loss,
        "joint_net_loss_policy": case.policy_loss,
        "joint_net_loss_best_individual_tie": case.robust_policy_loss,
        "individual_action_detail": witness(
            case.questions, j, tables[case.questions][j]
        ),
    }


def group(tables, fee):
    rows = [compare(q, arms, fee) for q, arms in tables.items()]
    disjoint = [r for r in rows if set(r.joint).isdisjoint(r.marginal)]
    return {
        "fee": fee,
        "question_pairs": len(rows),
        "different_first_actions": sum(r.joint[0] != r.marginal[0] for r in rows),
        "disjoint_actions": len(disjoint),
        "joint_choices": dict(Counter(NAMES[r.joint[0]] for r in rows)),
        "individual_choices": dict(Counter(NAMES[r.marginal[0]] for r in rows)),
        "individual_action_strict_answer_loss": sum(
            tables[r.questions][r.marginal[0]].unavoidable_loss > 0 for r in rows
        ),
        "joint_action_strict_answer_loss": sum(
            tables[r.questions][r.joint[0]].unavoidable_loss > 0 for r in rows
        ),
        "policy_loss_count": sum(r.policy_loss > 0 for r in rows),
        "unavoidable_policy_loss_count": sum(r.robust_policy_loss > 0 for r in rows),
        "max_policy_loss": describe(max(rows, key=lambda r: r.policy_loss), tables),
        "max_unavoidable_policy_loss": describe(
            max(rows, key=lambda r: r.robust_policy_loss), tables
        ),
        "max_action_only_loss": describe(
            max(rows, key=lambda r: r.action_loss), tables
        ),
        "max_disjoint_action_loss": describe(
            max(disjoint, key=lambda r: r.action_loss), tables
        )
        if disjoint
        else None,
    }


def study(noise):
    tables = {q: table(q, noise) for q in combinations(QUESTIONS, 2)}
    if len(tables) != 78:
        raise ArithmeticError("missing question pairs")
    return {
        "noise_variance": noise,
        "same_action": same_action(tables),
        "by_fee": [group(tables, fee) for fee in COSTS],
    }


def audit():
    return {
        "questions": QUESTIONS,
        "action_order": NAMES,
        "rule_order": ANSWERS,
        "tolerance": TOL,
        "by_variance": [study(noise) for noise in NOISE],
        "note": "Integer direction representatives are normalized. z is the sign of the one noisy measurement. Loss is joint reward net of one fee. Same-action counts include stopping and do not depend on the fee.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
