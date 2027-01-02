"""R5949. Exact toolwise ceilings after all forecasts and schedules are fixed."""

import numpy as np
import rtm_reliance_plan as plan
import rtm_reliance_risk as risk

REG = "6b1324d75fae21e71c6f79b7b241d438a8f03e6e"
DEST = plan.data.file(5949, "reliance-bound")
policy = plan.policy


def bounds(v):
    mass = policy.trust.worlds()["mass"]
    answers = policy.fit.HYP.astype(bool)
    # One answer assignment per tool, jointly fixing the inspection outcomes
    # and all three targets in every scenario. No native answer is read.
    cost = np.empty((*v["prior"].shape[:2], 2, 5, 24, 6))
    for k, bits in enumerate(answers):
        y = np.broadcast_to(bits, (24, 4))
        targets = y[:, policy.fit.OTHER]
        for i, j in np.ndindex(cost.shape[:2]):
            rule = risk._risk(
                v["prior"][i, j],
                v["conditional"][i, j],
                v["weight"][i, j, :1],
                v["mask"][i, j, :1],
                v["estimate"][:1],
                mass,
                y,
                targets,
            )[0]
            cost[i, j, ..., k] = rule[0]
    diff = cost - cost[:, :1]
    best = diff.max(-1).mean(-1)
    worst = diff.min(-1).mean(-1)
    return {
        "hypothesis": answers,
        "cost": cost,
        "upper": best,
        "lower": worst,
        "impossible": best < 0.005,
    }


def report():
    v = plan.io.load(plan.DEST, plan.PINS[5946])
    return {
        "run": 5949,
        "registration": REG,
        "plan": plan.PINS[5946],
        "arms": policy.ARMS,
        "worlds": policy.trust.WORLDS,
        "rules": ["select", "always"],
        "axes": "cost=model,arm,rule,world,tool,assignment. Bounds on mean saving of joint versus each arm. Filter only.",
    }, bounds(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
