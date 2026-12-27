"""HOOPOE. Learn a shared flag error rate and value two sequential audits."""

import json
from fractions import Fraction as Q
from math import comb

import rtm_repair_memodaydory_whistler as w


def validation(n, k):
    """Likelihood of k mismatches under each epoch rate, and its posterior."""
    likelihoods = tuple(comb(n, k) * e**k * (1 - e) ** (n - k) for e in w.ERRORS)
    return likelihoods, tuple(x / sum(likelihoods) for x in likelihoods)


def initial(posterior):
    # The ordinary pair leaves the prior unchanged under each law and rate.
    return tuple(tuple(p * q for q in w.PRIOR) for p in posterior)


def branches(joint, action):
    """Do not redraw a new rate between audits. Rows index a single fixed rate."""
    return tuple(
        zip(
            *(
                w.branches(row, action, e)
                for row, e in zip(joint, w.ERRORS, strict=True)
            ),
            strict=True,
        )
    )


def choose_joint(joint, remaining=2):
    law_mass = tuple(map(sum, zip(*joint, strict=True)))
    best = w.Plan(w.LAWS[law_mass.index(max(law_mass))], max(law_mass))
    if remaining:
        for action in w.MENUS["both"]:
            children = tuple(
                choose_joint(part, remaining - 1) for part in branches(joint, action)
            )
            net = sum(node.value for node in children) - w.COST[action] * sum(law_mass)
            if net > best.value:
                best = w.Plan(action, net, children)
    return best


def signature(plan):
    return (plan.action, tuple(map(signature, plan.children)))


def fixed(rate, menu="both"):
    return w.choose(w.PRIOR, w.MENUS[menu], rate)


def study():
    rows, comparisons = [], []
    oracle = {e: fixed(e) for e in w.ERRORS}
    split = fixed(Q(0), "split")
    for n in (0, 2, 8, 32, 128):
        totals = {}
        different = []
        for k in range(n + 1):
            likelihoods, posterior = validation(n, k)
            mean = sum(p * e for p, e in zip(posterior, w.ERRORS, strict=True))
            joint = choose_joint(initial(posterior))
            plug = fixed(mean)
            joint_value = plug_value = Q(0)
            for e, weight, prob in zip(w.ERRORS, likelihoods, posterior, strict=True):
                if not weight:
                    continue
                plans = {
                    "full": joint,
                    "mean": plug,
                    "old": oracle[0],
                    "split": split,
                    "oracle": oracle[e],
                }
                for name, plan in plans.items():
                    metrics = w.evaluate(plan, e)
                    assert metrics["net"] <= oracle[e].value
                    if name == "full":
                        joint_value += prob * metrics["net"]
                    if name == "mean":
                        plug_value += prob * metrics["net"]
                    counts = totals.setdefault(
                        (e, name),
                        dict.fromkeys(
                            ("success", "cost", "net", "flag", "split", "stop"), Q(0)
                        ),
                    )
                    for key in ("success", "cost", "net"):
                        counts[key] += weight * metrics[key]
                    counts[metrics["first"]] += weight
            assert joint.value == joint_value >= plug_value
            if signature(joint) != signature(plug):
                different.append(
                    {
                        "mismatches": k,
                        "full": signature(joint),
                        "mean": signature(plug),
                        "posterior_gain": joint_value - plug_value,
                    }
                )
        for (e, name), totals_row in totals.items():
            assert sum(totals_row[key] for key in ("flag", "split", "stop")) == 1
            assert totals_row["net"] == totals_row["success"] - totals_row["cost"]
            rows.append({"n": n, "actual": e, "policy": name, **totals_row})
        prior_net = {
            name: sum(totals[e, name]["net"] for e in w.ERRORS) / len(w.ERRORS)
            for name in plans
        }
        assert (
            prior_net["oracle"]
            >= prior_net["full"]
            >= max(prior_net[key] for key in ("mean", "split", "old"))
        )
        comparisons.append({"n": n, "prior_net": prior_net, "different": different})
    return {
        "training_cost": "n independent flag/copy comparisons shared by all policies, excluded from per-tool cost",
        "first_action_probabilities": ["flag", "split", "stop"],
        "rows": rows,
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
