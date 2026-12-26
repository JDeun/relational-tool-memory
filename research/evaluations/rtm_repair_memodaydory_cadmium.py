"""CADMIUM. Price a shared reference once and condition all joint scores on the world."""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

PRICE = Q(1, 64)
ITEMS = range(4)
SIGNS = (-1, 1)


def prediction(mean):
    return 1 if mean >= 0 else -1


def gain(mass, means, branches):
    """Conditional improvement in Bayes accuracy for each question before a call."""
    if sum(p for p, _ in branches.values()) != mass:
        raise ArithmeticError("reference distribution")
    return tuple(
        (sum(p * abs(m[q]) for p, m in branches.values()) / mass - abs(means[q])) / 2
        for q in ITEMS
    )


def choose(delta, shared):
    if shared:
        return (sum(delta) > PRICE,) * 4
    return tuple(d > PRICE for d in delta)


def policies(delta):
    """Each record is (inspection mask, shared draw, response model).

    Forced controls charge the same request price even when a duplicate arrives.
    A planner who knows that only a copy will return instead selects no inspection.
    """
    allq = (True,) * 4
    one = choose(delta, False)
    return {
        "none": ((False,) * 4, True, "copy"),
        "copy": (allq, True, "copy"),
        "blind": (allq, True, "blind"),
        "blind_select": (one, False, "blind"),
        "always_shared": (allq, True, "fresh"),
        "always_separate": (allq, False, "fresh"),
        "select_shared": (choose(delta, True), True, "fresh"),
        "select_separate": (one, False, "fresh"),
    }


def evaluate(world, target, old, updated, mask, shared, mode, copy):
    """Compute conditional hit probabilities given all six old products and the world."""
    correct = []
    for y in SIGNS:
        draws = (
            updated[y] if mode == "fresh" else updated[copy] if mode == "blind" else old
        )
        correct.append(
            tuple(
                int(prediction(draws[i] if mask[i] else old[i]) == target[i])
                for i in ITEMS
            )
        )
    # The seventh product is independent across requests only given W.
    p = Q(3 if world[2] == 1 else 1, 4)
    a, b = correct
    hits = tuple((1 - p) * x + p * y for x, y in zip(a, b, strict=True))
    joint = (1 - p) * prod(a) + p * prod(b) if shared else prod(hits)
    return hits, joint


def empty():
    return {k: Q() for k in ("before", "hit", "fix", "lose", "selected", "cost", "net")}


def add(state, mass, before, hit, inspection, cost):
    state["before"] += mass * before
    state["hit"] += mass * hit
    state["fix"] += mass * (not before) * hit
    state["lose"] += mass * before * (1 - hit)
    state["selected"] += mass * inspection
    state["cost"] += mass * cost
    state["net"] += mass * (hit - before - cost)


def audit():
    import rtm_repair_memodaydory_rhenium as r

    results = {
        k: {"questions": [empty() for _ in ITEMS], "joint": Q(), "calls": Q()}
        for k in policies((0,) * 4)
    }
    total = joint_old = Q()
    for z in product(SIGNS, repeat=6):
        mass, old = r.posterior(z)
        branches = {s: r.posterior(z + (s,)) for s in SIGNS}
        delta = gain(mass, old, branches)
        rules = policies(delta)
        updated = {k: m for k, (_, m) in branches.items()}
        for world, weight in r.worlds(z):
            total += weight
            target = r.targets(world)
            before = [int(prediction(old[i]) == target[i]) for i in ITEMS]
            joint_old += weight * prod(before)
            for key, (mask, shared, mode) in rules.items():
                hits, joint = evaluate(
                    world, target, old, updated, mask, shared, mode, z[4]
                )
                stats = results[key]
                stats["joint"] += weight * joint
                stats["calls"] += weight * (int(any(mask)) if shared else sum(mask))
                for i in ITEMS:
                    cost = PRICE * mask[i] / (4 if shared else 1)
                    add(
                        stats["questions"][i], weight, before[i], hits[i], mask[i], cost
                    )
    if total != 1:
        raise ArithmeticError("mass")
    for stats in results.values():
        stats["mix"] = {k: sum(x[k] for x in stats["questions"]) / 4 for k in empty()}
        stats["joint_delta"] = stats["joint"] - joint_old
        v = stats["mix"]
        if stats["calls"] * PRICE != 4 * v["cost"] or stats["joint"] > min(
            q["hit"] for q in stats["questions"]
        ):
            raise ArithmeticError("joint accounting")
        for q in stats["questions"]:
            if (
                q["fix"] - q["lose"] != q["hit"] - q["before"]
                or q["net"] != q["hit"] - q["before"] - q["cost"]
            ):
                raise ArithmeticError("change accounting")
    if (
        results["copy"]["joint"] != joint_old
        or results["copy"]["mix"]["fix"] + results["copy"]["mix"]["lose"] != 0
    ):
        raise ArithmeticError("duplicate changed a prediction")
    if (
        results["always_shared"]["mix"]["hit"]
        != results["always_separate"]["mix"]["hit"]
    ):
        raise ArithmeticError("inconsistent marginals")
    for mode in ("shared", "separate"):
        if results["select_" + mode]["mix"]["net"] < max(
            Q(), results["always_" + mode]["mix"]["net"]
        ):
            raise ArithmeticError("nonoptimal selection")
    return {"price": PRICE, "scores": results}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, default=str, allow_nan=False))
