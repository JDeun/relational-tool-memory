"""Post-score upper bounds for action selection on the frozen training A paths.

No counterfactual model output is simulated. Each option keeps the observed
decision together with its own continuation flag. No cross-site pooling.
"""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_field_cost import ARMS, TIMED_DIRECT
from rtm_repair_memodaydory_null_audit import row_order
from rtm_repair_memodaydory_oracle_dp import solve

REGISTRATION = "8b54bbf02bd7f5f8378ba24d1a7b2b897fa6cbc4"


def _options(z, y, layout):
    rows = row_order(layout)
    active = z["amplitude"][1] != 0
    selected = {}
    changes = {}
    for key in ("bits", "pending"):
        observed = z[key][:3]
        frozen = np.where(active, observed, observed[0])
        changes[key] = (frozen != observed).sum(axis=(1, 2)).tolist()
        selected[key] = frozen.reshape(3, 64)[:, rows]
    good = selected["bits"] == y.ravel()[rows]
    values = np.stack([good, selected["pending"]], axis=-1).astype(np.int64)
    return values.transpose(1, 2, 0, 3), changes


def analyze(z, y, layout, metrics):
    """Require a verified score table in original scenario order."""
    if metrics["arms"] != list(ARMS) or metrics["timedDirect"] != list(TIMED_DIRECT):
        raise ValueError("Unexpected action or control order")
    scores = metrics["scores"]
    direct = [scores[k] for k in metrics["direct"]]
    full = max(x["hits"] for x in direct)
    omitted = np.max([x["omissionHits"] for x in direct], axis=0)
    min_pending = min(scores[ARMS[i]]["pending"] for i in TIMED_DIRECT)
    options, changes = _options(z, y, layout)
    baseline = options[:, :, 0, 0].sum(axis=1).tolist()
    if baseline != scores["base"]["scenarioHits"]:
        raise ValueError("Unmatched group assignments")
    fixed = int(options[:, :, 1, 0].sum())
    result = {
        "directHits": full,
        "directHitsAfterOmission": omitted.tolist(),
        "timedDirectMinimumPending": min_pending,
        "activeRows": int(np.count_nonzero(z["amplitude"][1])),
        "inactiveDiscrepanciesByAction": changes,
        "observedWriteHits": scores["write"]["hits"],
        "fixedWriteHits": fixed,
        "menus": {},
    }
    together = options.reshape(8, 4, 2, 3, 2).sum(axis=2)
    for group, data in (("pair", together), ("row", options)):
        for name, count in (("IgnoreWrite", 2), ("IgnoreWriteReverse", 3)):
            answer = solve(data[:, :, :count], full, omitted)
            cost = answer["minimumPendingForWin"]
            result["menus"][group + name] = {
                **answer,
                "netGainOverFixedWrite": answer["bestHits"] - fixed,
                "minimumErrors": 64 - answer["bestHits"],
                "possibleWithFewerPending": cost is not None and cost < min_pending,
            }
    return result


def report(folder, seal):
    records = {}
    for stem in ("children", "checks", "scores"):
        record = json.loads((folder / f"{stem}.json").read_text())
        if record.get("seal") != seal:
            raise ValueError(f"Unexpected receipt in {stem}")
        records[stem] = record
    from rtm_repair_memodaydory_field_score import load, run
    from rtm_repair_memodaydory_field_score import report as score

    if score("score", folder, seal) != records["scores"]:
        raise ValueError("Reproduce unchanged primary scores first")
    from rtm_repair_memodaydory_slope_prepare import design, targets

    data = load(folder, seal)
    layout = design(984101)[1]
    y = targets(984101)[0].reshape(8, 8)
    plans = {}
    for i, plan in enumerate(run.PLANS):
        key = str(plan[1])
        metrics = records["scores"]["plans"][key]["metrics"]
        z = {k: v[i] for k, v in data.items()}
        plans[key] = {
            "plan": list(plan),
            "parityPassed": records["checks"]["plans"][key]["passed"],
            **analyze(z, y, layout, metrics),
        }
    return {
        "registration": REGISTRATION,
        "seal": seal,
        "trainingOnly": True,
        "oracleUsesLabels": True,
        "actions": list(ARMS[:3]),
        "plans": plans,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
