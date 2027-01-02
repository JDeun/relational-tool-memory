"""R5936. Independent native targets and held costs for the other three descriptions."""

import rtm_exemplar_observe as obs

plan = obs.plan
DEST = plan.source.file(5936, "exemplar-score")


def report():
    v = plan.io.load(plan.DEST, plan.PINS[5934])
    a = plan.io.load(obs.DEST, plan.PINS[5935])
    t = plan.source.trial.targets(plan.source.data.build(0))
    result = plan.risk.aggregate(v, {**a, **t})
    return {
        "run": 5936,
        "registration": plan.REG,
        "plan": plan.PINS[5934],
        "observed": plan.PINS[5935],
        "candidate": bool(result["candidate"]),
        "arms": plan.fit.ARMS,
        "rates": plan.fit.Q,
        "columns": plan.source.trial.COLUMNS,
        "axes": "cost=model,arm,actual noise. tool appends held tool. delta=control minus joint. trustDelta=always trust minus matched at .25.",
    }, {**t, **result}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
