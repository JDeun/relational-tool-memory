"""R5847. Score both preregistered variants from the frozen prediction and verification lists."""

import json

import numpy as np
import rtm_context_metrics as stats
import rtm_context_plan as plan
import rtm_context_trial as trial

io = plan.io
ARMS = plan.pred.ARMS
LOCKS = (
    "6d445fce26e2d1acac2c11aeba99fd13b0ffcb6b94d6ce94a87c6d11502fe15a",
    "53569829727f09224754107fd012f537c5137455463df7733fb103ee4d6fae74",
)
CONDITIONS = ("original", "withoutPeriod")
SCHEDULE = ("own", "damaged", "sameChecks")
DEST = plan.file(5847, "score")


def load(index, lock):
    path = plan.file((5843, 5846)[index], "plan")
    values = io.load(path, lock)
    meta = json.loads(path.read_text())
    if (
        tuple(meta["arms"]) != ARMS
        or tuple(meta["models"]) != plan.MODELS
        or meta["plain"] != bool(index)
        or meta["registration"] != plan.data.REG
        or meta["extension"] != plan.ADD
    ):
        raise ValueError("Changed predictions")
    for key, selection in (
        ("prob", "pay"),
        ("badProb", "badPay"),
        ("fixedProb", "fixedPay"),
    ):
        prob = values[key]
        if prob.shape != (2, len(ARMS), 48):
            raise ValueError("Unexpected shape")
        np.testing.assert_array_equal(
            values[selection], np.stack([plan.pred.policy.purchase(x) for x in prob])
        )
    return values


def report():
    plans = [load(i, lock) for i, lock in enumerate(LOCKS)]
    values = trial.execute(plans, ARMS.index("neutral"))
    lead = values["prob"].shape[:3]
    results = []
    overview = {}
    for i, j, k in np.ndindex(lead):
        x = stats.metrics(
            values["prob"][i, j, k], values["truth"], values["cost"][i, j, k]
        )
        results.append(x)
        best = int(np.argmin(x["post"][1:]) + 1)
        overview["/".join([SCHEDULE[i], CONDITIONS[j], plan.MODELS[k]])] = {
            "semantic": bool(x["semantic"][0]),
            "ordered": int(x["order"][0]),
            "pre": float(x["pre"][0]),
            "post": float(x["post"][0]),
            "noWrite": float(x["post"][1]),
            "bestControl": ARMS[best],
            "bestCost": float(x["post"][best]),
            "originalStructural": bool(x["passes"][1 : plan.pred.BASE_COUNT].all()),
            "expandedStructural": bool(x["passes"][1:].all()),
        }
    for name in results[0]:
        values[name] = np.stack([x[name] for x in results]).reshape(*lead, len(ARMS))
    values["randomCost"] = 0.75 * values["pre"] + 0.01
    values["selectionSaving"] = values["randomCost"] - values["post"]
    values["costByTool"] = values["cost"].reshape(*lead, len(ARMS), 12, 4).mean(-1)
    values["scale"] = np.stack([x["scale"] for x in plans])
    values["payChange"] = (values["mask"][0, 0] != values["mask"][0, 1]).sum(-1) // 2
    values["periodEffect"] = np.abs(values["prob"][0, 0] - values["prob"][0, 1]).mean(
        -1
    )
    values["damageEffect"] = np.abs(values["prob"][1] - values["prob"][0]).mean(-1)
    meta = {
        "run": 5847,
        "registration": plan.data.REG,
        "extension": plan.ADD,
        "plans": LOCKS,
        "observations": trial.OLD,
        "conditions": CONDITIONS,
        "models": plan.MODELS,
        "arms": ARMS,
        "schedule": SCHEDULE,
        "summary": overview,
        "sharedWithOracleGrouping": float(values["sharedCost"].mean()),
        "axes": "schedule,condition,model,arm[,question]. Checks in flattened C order [armIndex,question,name,marker,stage,exception,raw,clean], targets omit armIndex. Delta = control minus RTM. Period and damage effects are mean absolute prediction changes. Tool is the inference unit.",
        "tools": trial.native.NAMES,
    }
    return meta, values


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
