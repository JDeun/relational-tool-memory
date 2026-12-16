"""R809. Value of perfectly checking one provenance bit in a concurrent group."""

import json

import numpy as np
import rtm_notice_direction as direction
import torch


def choose(scores):
    top = scores == scores.max(axis=-1, keepdims=True)
    return top / top.sum(-1, keepdims=True)


def panel(run, traces, y, novel):
    order, swap, u, _, rates = run.assignments()
    truth = np.broadcast_to(rates["mixed"], order.shape)
    match = (u < truth) ^ swap
    rows = traces[order, swap.astype(int)]
    a, c, _, r = np.moveaxis(rows[..., :8, :], -1, 0)
    final = rows[..., -1, 3]
    h = direction.estimate(np.where(match[..., None], r, 1 - r), np.where(match, final, 1 - final), truth[:, 0])[
        "independent"
    ]
    p = run.study.method.trial.cue.update(r, np.where(match[..., None], h, 1 - h))
    return a, c, p, swap, y[order, :8], novel[order]


def allocation(a, c, p):
    uncertainty = p[..., 0] * (1 - p[..., 0])
    value = uncertainty * (a[..., 0] - c[..., 0]) ** 2
    return {
        "none": np.zeros_like(value),
        "all": np.ones_like(value),
        "uniform": np.full_like(value, 0.25),
        "uncertainty": choose(uncertainty),
        "value": choose(value),
    }


def evaluate(a, c, p, swap, y, unseen):
    w = allocation(a, c, p)
    before = (c + p * (a - c) - y) ** 2
    after = (np.where(swap[..., None], c, a) - y) ** 2
    loss = {k: before + v[..., None] * (after - before) for k, v in w.items()}
    report = {}
    for name, t in (("first", slice(1)), ("eight", slice(8))):
        score = {k: float(v[..., t].mean()) for k, v in loss.items()}
        gain = {k: v - score["value"] for k, v in score.items() if k != "value"}
        report[name] = {
            "brier": score,
            "gain": gain,
            "novelVsNone": float((before - loss["value"])[unseen][..., t].mean()),
        }
    g = report["eight"]["gain"]
    report["pass"] = (
        g["none"] >= 0.001 and min(g["uniform"], g["uncertainty"]) >= 0.0005 and report["eight"]["novelVsNone"] >= 0
    )
    return report


def audit(version):
    run, x, y, novel, seal = direction.data(version)
    report = evaluate(*panel(run, x, y, novel))
    ref = json.loads((direction.ROOT / "rtm-autoresearch-808-direction.json").read_bytes())["data"][str(version)]
    assert ref["source"] == seal and abs(ref["brier"]["independent"] - report["eight"]["brier"]["none"]) < 1e-12
    return {"source": seal, **report}


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = {str(k): audit(k) for k in (803, 806)}
    direction.b.decoder.print_report(
        {
            "run": 809,
            "newTargets": 0,
            "hypotheticalSourceCheck": True,
            "data": data,
            "advance": all(row["pass"] for row in data.values()),
        }
    )
