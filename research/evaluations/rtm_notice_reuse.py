"""R812. Verify provenance once, then let current observations withhold or resume reuse."""

import json

import numpy as np
import rtm_notice_verification as check
import torch


def threshold_bound(r, change, hold, full):
    # Only positive weighted original cases can change the loss.
    active = change != 0
    values = r[active]
    if not len(values):
        return {"distinct": 0, "best": hold, "gain": 0.0, "possible": False}
    unique, index = np.unique(values, return_inverse=True)
    costs = np.bincount(index, weights=change[active])
    losses = hold + np.r_[0, np.cumsum(costs[::-1])] / change.size
    assert abs(losses[-1] - full) < 1e-12
    best = float(losses.min())
    gain = min(hold, full) - best
    return {"distinct": len(unique), "best": best, "gain": gain, "possible": gain >= 0.0005}


def audit(version):
    run, x, y, novel, seal = check.direction.data(version)
    a, c, p, swap, label, mask = check.panel(run, x, y, novel)
    order = run.assignments()[0]
    r = x[order, swap.astype(int), :8, 3]
    selected = check.allocation(a, c, p)["value"][..., None]
    weight = selected * (~swap[..., None])
    original = (a - label) ** 2
    baseline = (c + p * (a - c) - label) ** 2
    hold = baseline + (selected * swap[..., None]) * ((c - label) ** 2 - baseline)
    change = weight * (original - baseline)
    use = r > 0.5
    loss = {"none": baseline, "hold": hold, "full": hold + change, "candidate": hold + change * use}
    brier = {k: float(v.mean()) for k, v in loss.items()}
    old = json.loads((check.direction.ROOT / "rtm-autoresearch-809-verification.json").read_bytes())["data"][
        str(version)
    ]
    assert seal == old["source"]
    for k, v in (("full", "value"), ("none", "none")):
        assert abs(brier[k] - old["eight"]["brier"][v]) < 1e-12
    gains = {k: v - brier["candidate"] for k, v in brier.items() if k != "candidate"}
    unseen = float((loss["full"] - loss["candidate"])[mask].mean())
    bound = threshold_bound(r, change, brier["hold"], brier["full"])
    assert bound["best"] <= brier["candidate"] + 1e-12
    return {
        "source": seal,
        "brier": brier,
        "gain": gains,
        "novel": unseen,
        "selectedOriginalPerOrder": float(weight.sum() / len(order)),
        "heldRequestsPerOrder": float((weight * ~use).sum() / len(order)),
        "holdTransitionsPerOrder": float((weight * (use[..., :-1] & ~use[..., 1:])).sum() / len(order)),
        "returnTransitionsPerOrder": float((weight * (~use[..., :-1] & use[..., 1:])).sum() / len(order)),
        "bound": bound,
        "pass": gains["none"] >= 0.001 and min(gains["hold"], gains["full"]) >= 0.0005 and unseen >= 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = {str(k): audit(k) for k in (803, 806)}
    check.direction.b.decoder.print_report(
        {
            "run": 812,
            "newTargets": 0,
            "cohorts": rows,
            "advance": all(v["pass"] for v in rows.values()),
            "stopThresholdSearch": not all(v["bound"]["possible"] for v in rows.values()),
        }
    )
