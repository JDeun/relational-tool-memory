"""CHERRYBARB. The dependence class is sampled once, not at each step.

Given V=(V0,V1), the class has no effect on U or the observation stream.
Marginalizing the class therefore preserves the optimal finite-horizon policy.
The mixture weights for V are (5,1,1,1)/8. The conditional probabilities of
the common class given V are (3/5,0,0,1), also after any observed history.
We cross-check that projection against separately propagated class likelihoods.

For fixed schedules the classes differ only in E[V0 V1] (0 vs 1).
One device alone cannot distinguish them. With rho>0, an X from each
device has a cross moment differing by (9*bias/16)^2 rho^gap. With rho=0,
only X at time zero and any Y carry device information. All other X's
integrate out as independent fair signs. A signal from each device then
suffices by the same product argument (initial U has a nonzero mean).
These are distributional claims. Individual records, especially with
adaptive stopping, are assessed by their actual likelihood ratios.
"""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_ribbonray as r

MIX = "mixture"
INDEPENDENT = "independent"
POLICIES = (MIX, *r.KINDS, INDEPENDENT)


def initial(model):
    if model.kind in r.KINDS:
        return r.start(model)
    # Independence is a prior approximation only. Keep the induced
    # dependence from shared U after a measurement in all policies.
    pair = {MIX: (5, 1, 1, 1), INDEPENDENT: (9, 3, 3, 1)}[model.kind]
    a, b = model.initial.as_integer_ratio()
    return r.ray(k * v for k in (a, b - a) for v in pair)


def common_probability(state):
    return Q(3 * (state[0] + state[4]) + 5 * (state[3] + state[7]), 5 * sum(state))


def identifiable(schedule, rho):
    """For the nonzero initial mean and measurement strengths in this study."""
    devices = {
        t % 2
        for t, n in enumerate(schedule)
        if n == 2 or (n == 1 and (rho > 0 or t == 0))
    }
    return len(devices) == 2


def fixed_schedules(model):
    """Verify the criterion against both transcript laws, including all ties."""
    totals = {}

    def walk(t, history, states, mass):
        if t == r.END:
            bucket = totals.setdefault(history, [Q(0), Q(0), Q(0)])
            bucket[0] += mass[0]
            bucket[1] += mass[1]
            bucket[2] += abs(mass[0] - mass[1]) / 2
            return
        for n in range(3):
            branches = (r.outcomes(model, t, s, n) for s in states)
            for (x, p, a), (y, q, b) in zip(*branches, strict=True):
                assert x == y
                walk(
                    t + 1,
                    history + (n,),
                    (r.step(model, a), r.step(model, b)),
                    (mass[0] * p, mass[1] * q),
                )

    walk(0, (), tuple(initial(model._replace(kind=k)) for k in r.KINDS), (Q(1), Q(1)))
    assert len(totals) == 3**r.END
    for actions, (a, b, tv) in totals.items():
        assert a == b == 1
        assert (tv > 0) == identifiable(actions, model.rho)
    return {
        "rho": model.rho,
        "schedules": len(totals),
        "indistinguishable": sum(tv == 0 for _, _, tv in totals.values()),
        "X_only_indistinguishable": sum(
            tv == 0 for plan, (_, _, tv) in totals.items() if 2 not in plan
        ),
        "max_tv": max(tv for _, _, tv in totals.values()),
    }


def evidence_row():
    return {
        "tv": Q(0),
        "unchanged_mass": Q(0),
        "both_devices_mass": Q(0),
        "mean_common_given_single": Q(0),
        "mean_common_given_common": Q(0),
        "min_common": Q(1),
        "max_common": Q(0),
    }


def accumulate(row, single, common, state, actions):
    # These are probabilities of the very same path conditioned on each type.
    posterior = common / (single + common)
    assert common_probability(state) == posterior
    mass = (single + common) / 2
    row["tv"] += abs(single - common) / 2
    row["unchanged_mass"] += mass * (single == common)
    row["both_devices_mass"] += mass * (any(actions[::2]) and any(actions[1::2]))
    row["mean_common_given_common"] += common * posterior
    row["mean_common_given_single"] += single * posterior
    row["min_common"] = min(row["min_common"], posterior)
    row["max_common"] = max(row["max_common"], posterior)


def average(rows):
    return {k: (rows["single"][k] + rows["common"][k]) / 2 for k in rows["single"]}


def evaluate(model):
    """Plan with one prior. Score the resulting actions under both true laws."""
    belief = initial(model)
    truths = tuple(initial(model._replace(kind=k)) for k in r.KINDS)
    rows = {k: {"hits": Q(0), "reports": Q(0)} for k in r.KINDS}
    evidence = [evidence_row() for _ in range(r.END)]
    path_mass = [[Q(0), Q(0)] for _ in range(r.END)]

    def visit(t, agent, states, mass, actions):
        action = r.choose(model, t, agent)[0]
        plan = actions + (action,)
        branches = (r.outcomes(model, t, s, action) for s in (agent, *states))
        for (obs, prob, updated), (x, p, a), (y, q, b) in zip(*branches, strict=True):
            assert obs == x == y
            sign = r.answer(updated)
            weights = (mass[0] * p, mass[1] * q)
            if model.kind == MIX:
                assert sum(weights) == prob * sum(mass)
                accumulate(evidence[t], *weights, updated, plan)
            for i, (k, w, post) in enumerate(
                zip(r.KINDS, weights, (a, b), strict=True)
            ):
                path_mass[t][i] += w
                rows[k]["hits"] += w * r.credit(model, post, sign)
                rows[k]["reports"] += w * action
            if t + 1 < r.END:
                visit(
                    t + 1,
                    r.step(model, updated),
                    (r.step(model, a), r.step(model, b)),
                    weights,
                    plan,
                )

    visit(0, belief, truths, (Q(1), Q(1)), ())
    assert all(a == b == 1 for a, b in path_mass)
    for row in rows.values():
        row["fee"] = model.cost * row["reports"]
        row["net"] = row["hits"] - row["fee"]
    rows["mean"] = average(rows)
    if model.kind != INDEPENDENT:
        key = "mean" if model.kind == MIX else model.kind
        assert rows[key]["net"] == r.choose(model, 0, belief)[1]
    if model.kind == MIX:
        previous = Q(0)
        for row in evidence:
            assert (
                row["mean_common_given_single"] + row["mean_common_given_common"] == 1
            )
            assert row["unchanged_mass"] + row["both_devices_mass"] >= 1
            assert previous <= row["tv"] <= 1
            previous = row["tv"]
            row["best_class_accuracy"] = (1 + previous) / 2
    return rows, evidence


def case(model):
    policies = {}
    for name in POLICIES:
        policies[name], diagnostics = evaluate(model._replace(kind=name))
        if name == MIX:
            evidence = diagnostics
    oracle = {k: policies[k][k] for k in r.KINDS}
    oracle["mean"] = average(oracle)
    policies["oracle"] = oracle
    deltas = {
        k: {
            name: policies[MIX][k]["net"] - row[k]["net"]
            for name, row in policies.items()
            if name != MIX
        }
        for k in (*r.KINDS, "mean")
    }
    for k, row in deltas.items():
        assert row["oracle"] <= min(row.values())
        if k == "mean":
            assert all(v >= 0 for n, v in row.items() if n != "oracle")
    return {
        "rho": model.rho,
        "cost": model.cost,
        "policies": policies,
        "mixture_net_minus": deltas,
        "mixture_type_evidence_by_step": evidence,
    }


def study():
    base = r.Model(MIX, Q(3, 4), Q(1), Q(7, 8), Q(1, 32))
    correlations = (Q(1), Q(1, 3), Q(0))
    return {
        "initial": base.initial,
        "bias": base.bias,
        "horizon": r.END,
        "class_prior_common": Q(1, 2),
        "fixed_schedules": [
            fixed_schedules(base._replace(rho=rho)) for rho in correlations
        ],
        "cases": [
            case(base._replace(rho=rho, cost=cost))
            for rho, cost in product(correlations, (Q(1, 32), Q(1, 12)))
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
