"""R5947. Evaluate fixed policies against fresh reports and separately executed targets."""

import numpy as np
import rtm_reliance_enumerate as audit
import rtm_reliance_plan as plan
import rtm_reliance_risk as risk
import rtm_reliance_trial as trial

policy = plan.policy
DEST = plan.data.file(5947, "reliance-score")


def report():
    v = plan.io.load(plan.DEST, plan.PINS[5946])
    for k, z in policy.trust.policies().items():
        np.testing.assert_array_equal(v[k], z)
    x = plan.io.load(plan.data.DEST, plan.src.OBS)
    paid = trial.observe(x)
    events = {**paid, **trial.targets(x)}
    result = risk.compute(v, events)
    worst = audit.check(v, events["truth"], result["mass"], result["tool"])
    return {
        "run": 5947,
        "registration": plan.REG,
        "plan": plan.PINS[5946],
        "observations": plan.src.OBS,
        "models": plan.prior.source.data.plan.MODELS,
        "arms": policy.ARMS,
        "policies": policy.trust.POLICIES,
        "rules": ["select", "always"],
        "worlds": policy.trust.WORLDS,
        "candidate": bool(result["candidate"]),
        "maxCostError": worst,
        "columns": trial.COLUMNS,
        "axes": "tool=model,arm,trust policy,rule,world,tool. cost omits tool. delta=arm minus joint. historyGain=policy minus filter. qualified=model,rule,world index 1 or 2.",
    }, {**result, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
