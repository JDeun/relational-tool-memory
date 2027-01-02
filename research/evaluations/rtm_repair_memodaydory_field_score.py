"""Training-only arm comparisons. Require the sealed archive and child cross-check."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_field_cost as cost
import rtm_repair_memodaydory_field_pass as run
import rtm_repair_memodaydory_field_run as prior
from rtm_repair_memodaydory_field_parity import verify

TRACE = "f145b8a2bfd19d820a170460863e9d0677cf8b2d5cac36ddcb4f696cbc9ff495"


def controls(trace, layout):
    """Restore physical order without exposing another fold's label to the head."""
    rows = prior.row_order(layout)
    if not np.array_equal(trace["rows"], rows):
        raise ValueError("Changed scenario order")
    active = trace["effective"]
    base = trace["base"]
    later = trace["later"]
    stop = np.where(abs(later) >= prior.C, later, base)
    values = {"unmodified": base, "lateOnly": stop}
    for name in ("unary", "joint", "scalar", "virtual"):
        values["direct_" + name] = np.where(active, trace[name], stop)
    result = {}
    for name, value in values.items():
        bits = np.empty(64, dtype=bool)
        bits[rows] = value > 0
        result[name] = bits.reshape(8, 8)
    return result


def signals(z, trace):
    checks = {}
    rows = trace["rows"]
    for k in ("level", "trend", "joint", "amplitude", "message", "relation"):
        order = rows if k != "relation" else rows[:, ::2] // 2
        diff = abs(z[k][0].ravel()[order] - trace[k])
        checks[k] = float(diff.max())
    return checks


def details(z, y, layout):
    """Give paired gains and losses under joint or different routing."""
    correct = z["bits"] == y
    weak = abs(z["level"][1]) < 0.25
    dual = weak.reshape(8, 4, 2).all(2).repeat(2, axis=1)
    one = weak & ~dual
    groups = {
        "bothWeak": dual,
        "onlyWeak": one,
        "strong": ~weak,
        "en": (layout % 2 == 0).repeat(2, axis=1),
        "ko": (layout % 2 == 1).repeat(2, axis=1),
        "numeric": (layout // 2 % 2 == 0).repeat(2, axis=1),
        "category": (layout // 2 % 2 == 1).repeat(2, axis=1),
    }
    for i, name in enumerate(("api", "mcp", "library", "framework")):
        groups[name] = (layout // 8 == i).repeat(2, axis=1)
    same = y[:, ::2] == y[:, 1::2]
    groups.update(same=same.repeat(2, axis=1), different=(~same).repeat(2, axis=1))

    def compare(mask, i):
        a, b = z["pending"][1], z["pending"][i]
        return {
            "hits": int((mask & correct[i]).sum()),
            "candidateGain": int((mask & correct[1] & ~correct[i]).sum()),
            "candidateLoss": int((mask & ~correct[1] & correct[i]).sum()),
            "samePending": int((mask & a & b).sum()),
            "earlier": int((mask & ~a & b).sum()),
            "later": int((mask & a & ~b).sum()),
            "bothEarlyChanges": int(
                (mask & ~a & ~b & (correct[1] != correct[i])).sum()
            ),
            "bothPendingChanges": int(
                (mask & a & b & (correct[1] != correct[i])).sum()
            ),
        }

    return {
        k: {
            "rows": int(mask.sum()),
            "arms": {arm: compare(mask, i) for i, arm in enumerate(run.ARMS)},
        }
        for k, mask in groups.items()
    }


def load(folder, seal):
    path = folder / "pass.json"
    if io.sha(path) != seal:
        raise ValueError("Unexpected commitment")
    info = json.loads(path.read_text())
    digest = info.pop("raw")
    version = info.pop("torch")
    if not version or info != run.expected():
        raise ValueError("Unexpected runtime")
    child = json.loads((folder / "children.json").read_text())
    if (
        child["seal"] != seal
        or child["raw"] != digest
        or child["warm"] != 1
        or child["main"] != 128
        or set(child["hashes"]) != {name + ".npz" for name, *_ in run.paths()}
    ):
        raise ValueError("Require all child cross-checks before scoring")
    data = io.load(path, seal)
    order = data.pop("order")
    if order.dtype != np.int64 or not np.array_equal(order, run.order()):
        raise ValueError("Schedule mismatch")
    spec = run.spec(3072)
    if set(spec) != set(data) or any(
        x.shape != (2, 8, 8, *spec[k][1])
        or x.dtype != spec[k][0]
        or not np.isfinite(x).all()
        for k, x in data.items()
    ):
        raise ValueError("Invalid capture")
    return data


def report(stage, folder, seal):
    data = load(folder, seal)
    params = run.load_params(folder)
    parent = folder.parent
    ref = io.load(parent / "rtm-dory2-sites-0e6fc0483" / "sites.json", prior.SEAL)
    previous = prior.verify(parent / "rtm-dory2-fields-472220dba", TRACE)
    if run.PLANS != prior.PLANS or tuple(cost.ARMS) != run.ARMS:
        raise ValueError("Unmatched sites or arms")
    for k in ("lengths", "briefLengths"):
        if not (data[k] == ref[k][:8]).all():
            raise ValueError("Different input budget")
    sizes = ref["briefLengths"][:8]
    tokens = int(sizes.sum())
    padded = int(sizes.max(axis=1).sum() * 8)
    if (tokens, padded) != (3418, 3848):
        raise ValueError("Wrong training panel")
    checks = {"seal": seal, "tokens": tokens, "paddedTokens": padded, "plans": {}}
    plans = []
    for i, plan in enumerate(run.PLANS):
        z = {k: v[i] for k, v in data.items()}
        param = {k: v[i] for k, v in params.items()}
        trace = previous[plan[1]]
        parity = verify(z, param, ref["states"][:8], ref["margin"][:8], plan)
        match = signals(z, trace)
        checks["plans"][str(plan[1])] = {
            "signalErrors": match,
            "parity": parity,
            "passed": bool(parity["passed"] and max(match.values()) <= 1e-9),
        }
        plans.append((plan, z, trace))
    if stage == "verify":
        return checks
    if stage != "score" or checks != json.loads((folder / "checks.json").read_text()):
        raise ValueError("Complete both parity checks first")
    from rtm_repair_memodaydory_slope_prepare import design, targets

    layout = design(984101)[1]
    y = targets(984101)[0].reshape(8, 8)
    result = {"seal": seal, "trainingOnly": True, "plans": {}}
    for plan, z, trace in plans:
        key = str(plan[1])
        scores = cost.summarize(z, y, layout, controls(trace, layout))
        result["plans"][key] = {
            "plan": list(plan),
            "metrics": scores,
            "groups": details(z, y, layout),
            "advance": bool(checks["plans"][key]["passed"] and scores["passed"]),
        }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            report(sys.argv[1], Path(sys.argv[2]), sys.argv[3]),
            sort_keys=True,
            allow_nan=False,
        )
    )
