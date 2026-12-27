"""WEEBILL. Equal mean flag noise with fixed versus shared uncertain rates."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_whistler as w

WORLDS = {"fixed": (Q(1, 4),), "mixed": (Q(0), Q(1, 2))}
SCALES = (Q(1, 2), Q(1), Q(2), Q(4))


def initial(rates):
    """Each row carries a fixed epoch rate and joint masses for H, L, C."""
    return tuple((e, tuple(p / len(rates) for p in w.PRIOR)) for e in rates)


@cache
def branches(state, action):
    pairs = [(e, w.branches(mass, action, e)) for e, mass in state]
    return tuple(tuple((e, part[i]) for e, part in pairs) for i in (0, 1))


@cache
def marginal(state):
    return tuple(map(sum, zip(*(mass for _, mass in state), strict=True)))


def price(state, action, scale):
    return sum(marginal(state)) * scale * w.COST[action]


@cache
def optimize(state, limit, scale):
    law = marginal(state)
    best = w.Plan(w.LAWS[law.index(max(law))], max(law))
    if limit:
        for action in w.MENUS["both"]:
            children = tuple(
                optimize(child, limit - 1, scale) for child in branches(state, action)
            )
            value = sum(c.value for c in children) - price(state, action, scale)
            if value > best.value:
                best = w.Plan(action, value, children)
    return best


def evaluate(plan, state, scale):
    """Forward-score a policy which cannot observe the true rate."""
    if not plan.children:
        return marginal(state)[w.LAWS.index(plan.action)], Q(0)
    scores = [
        evaluate(child, part, scale)
        for child, part in zip(plan.children, branches(state, plan.action), strict=True)
    ]
    return sum(s for s, _ in scores), price(state, plan.action, scale) + sum(
        c for _, c in scores
    )


def metrics(plan, state, scale):
    success, cost = evaluate(plan, state, scale)
    return {
        "first": plan.action if plan.children else "stop",
        "success": success,
        "cost": cost,
        "net": success - cost,
    }


def witness(plan, state, limit, scale):
    """First local strict regret on the fixed-mean policy's reachable paths."""
    queue = [(plan, state, limit, [])]
    for node, joint, left, prefix in queue:
        total = sum(marginal(joint))
        if not total:
            continue
        best = optimize(joint, left, scale)
        if node.children:
            parts = branches(joint, node.action)
            value = sum(optimize(part, left - 1, scale).value for part in parts)
            value -= price(joint, node.action, scale)
            for i, (child, part) in enumerate(zip(node.children, parts, strict=True)):
                queue.append((child, part, left - 1, prefix + [(node.action, i)]))
        else:
            value = marginal(joint)[w.LAWS.index(node.action)]
        if best.value > value:
            return {
                "path": prefix,
                "path_mass": total,
                "best": best.action,
                "mean": node.action,
                "conditional_loss": (best.value - value) / total,
            }
    return None


def study():
    rows = []
    first = None
    for limit in range(1, 6):
        for scale in SCALES:
            mean = optimize(initial(WORLDS["fixed"]), limit, scale)
            for world, rates in WORLDS.items():
                state = initial(rates)
                policy = optimize(state, limit, scale)
                optimal = metrics(policy, state, scale)
                frozen = metrics(mean, state, scale)
                upper = [
                    metrics(optimize(initial((e,)), limit, scale), initial((e,)), scale)
                    for e in rates
                ]
                oracle = {
                    k: sum(m[k] for m in upper) / len(upper)
                    for k in ("success", "cost", "net")
                }
                assert oracle["net"] >= optimal["net"] == policy.value >= frozen["net"]
                regret = optimal["net"] - frozen["net"]
                example = witness(mean, state, limit, scale)
                assert bool(example) == (regret > 0)
                if world == "fixed" or limit == 1:
                    assert not regret
                if regret and first is None:
                    first = {"limit": limit, "scale": scale, "world": world}
                rows.append(
                    {
                        "limit": limit,
                        "scale": scale,
                        "world": world,
                        "optimal": optimal,
                        "mean": frozen,
                        "oracle": oracle,
                        "regret": regret,
                        "witness": example,
                    }
                )
    return {"first_strict": first, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
