"""SHAD. Error and downstream regret from multiplying marginal reply likelihoods."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
from typing import NamedTuple

import rtm_repair_memodaydory_needlejaw as n
import rtm_repair_memodaydory_pikeperch as p

KEEPS = (Q(1, 2), Q(7, 8))


@cache
def kernel(lam, path):
    return n.kernel(lam, path)


@cache
def likelihoods(lam, path):
    # The chosen command is deterministic given the observed transcript.
    # Both likelihoods use only reached branches of that same tree.
    joint = sum(kernel(lam, path))
    independent = prod((sum(kernel(lam, (step,))) for step in path), start=Q(1))
    return joint, independent


def posterior(keep, left, right):
    mass = keep * left + (1 - keep) * right
    return mass, keep * left / mass


@cache
def second(lam):
    return p.solve(p.prior(lam), 4, n.FEE)


def forecast(old, keep):
    return keep * old + (1 - keep) * (1 - old)


@cache
def frozen(plan, lam):
    return p.evaluate(plan, p.prior(lam)).net(n.FEE)


class Term(NamedTuple):
    mass: Q
    product_mass: Q
    joint_brier: Q
    product_brier: Q
    posterior_mse: Q
    joint_net: Q
    product_net: Q
    command_change_mass: Q
    plan_change_mass: Q


@cache
def branch(old, keep, path):
    pair1, approx1 = likelihoods(old, path)
    pair0, approx0 = likelihoods(1 - old, path)
    mass, true = posterior(keep, pair1, pair0)
    approx_mass, estimate = posterior(keep, approx1, approx0)

    def brier(q):
        return keep * pair1 * (1 - q) ** 2 + (1 - keep) * pair0 * q**2

    def net(plan):
        # Weight both evaluations by the *true* first transcript mass.
        return keep * pair1 * frozen(plan, old) + (1 - keep) * pair0 * frozen(
            plan, 1 - old
        )

    joint = second(forecast(old, true))
    naive = second(forecast(old, estimate))
    best, other = net(joint), net(naive)
    if best < other or brier(estimate) - brier(true) != mass * (true - estimate) ** 2:
        raise ArithmeticError("conditional Bayes bound")
    return Term(
        mass,
        approx_mass,
        brier(true),
        brier(estimate),
        mass * (true - estimate) ** 2,
        best,
        other,
        mass * (joint[:3] != naive[:3]),
        mass * (joint != naive),
    )


def assess(tree, old, keep):
    paths = tuple(n.leaves(tree))
    terms = [branch(old, keep, path) for path in paths]
    totals = Term(*map(sum, zip(*terms, strict=True)))
    if totals.mass != 1 or totals.product_mass != 1:
        raise ArithmeticError("missing transcript mass")
    first = Q()
    for path in paths:
        weights = kernel(forecast(old, keep), path)
        hits, _ = p.terminal(weights, 4)
        first += hits - n.FEE * len(path) * sum(weights)
    return {
        "tree": tree,
        "first_net": first,
        **totals._asdict(),
        "loss": totals.joint_net - totals.product_net,
    }


def summary(rows):
    def mean(k):
        return sum(r[k] for r in rows) / len(rows)

    out = {
        "trees": len(rows),
        "errors": sum(r["posterior_mse"] > 0 for r in rows),
        "losses": sum(r["loss"] > 0 for r in rows),
        "error_without_loss": sum(
            r["posterior_mse"] > 0 and r["loss"] == 0 for r in rows
        ),
        "error_same_plan": sum(
            r["posterior_mse"] > 0 and not r["plan_change_mass"] for r in rows
        ),
        "changed_commands": sum(r["command_change_mass"] > 0 for r in rows),
        "changed_plans": sum(r["plan_change_mass"] > 0 for r in rows),
        "tree_means": {k: mean(k) for k in (*Term._fields[2:], "loss")},
    }
    for key in ("posterior_mse", "loss"):
        maximum = max(rows, key=lambda r: r[key])
        out["max_" + key] = maximum[key]
        out["max_" + key + "_example"] = maximum["tree"] if maximum[key] else None
    return out


def setting(old, keep):
    rows = [assess(tree, old, keep) for tree in n.trees()]
    peak = max(r["first_net"] for r in rows)
    immediate = [r for r in rows if r["first_net"] == peak]
    if len(rows) != 181 or peak != frozen(
        second(forecast(old, keep)), forecast(old, keep)
    ):
        raise ArithmeticError("first tree optimization mismatch")
    return {
        "old": old,
        "keep": keep,
        "all": summary(rows),
        "immediate": summary(immediate),
        "immediate_trees": [r["tree"] for r in immediate],
        "by_first": {
            str(cmd): summary([r for r in rows if r["tree"][0] == cmd])
            for cmd in p.OPTIONS
        },
        "rows": rows,
    }


def audit():
    return {
        "settings": [setting(old, keep) for old, keep in product(p.RATES, KEEPS)],
        "note": "Tree entries are first, after 0, after 1. -1 stops. Both Brier scores target the stay indicator. Posterior MSE is their difference. Loss is conditional next-tool net regret after fixing the full plan. Tree means use equal weights over trees, true probabilities within each tree.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
