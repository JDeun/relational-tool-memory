"""R5935. Seek one actual response per counterfactual inspection position."""

import rtm_exemplar_plan as plan

DEST = plan.source.file(5935, "exemplar-observe")


def report():
    plan.risk._frozen(plan.io.load(plan.DEST, plan.PINS[5934]))
    x = plan.source.data.build(0)
    return {
        "run": 5935,
        "registration": plan.REG,
        "plan": plan.PINS[5934],
        "columns": plan.source.trial.COLUMNS,
        "axes": "reply=tool,inspected. True for first message. Each scenario receives a single cell.",
    }, plan.source.trial.observe(x)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
