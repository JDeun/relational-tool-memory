"""GRASSQUIT. A likelihood crossing independent of the deployment prior."""

import json
import math
import statistics

import rtm_repair_memodaydory_meadowlark as m
import torch
from rtm_repair_memodaydory_meadowlark import c, i, y

START = 14101901
LIMIT = math.log(2000)


def passed(logs):
    top = logs.topk(2).values
    return top[0] - top[1] >= LIMIT


def sample(tool, est):
    settings = []
    points = []
    stopped = {}
    for n in range(1, 33):
        a, z = tool()
        settings.append(a)
        points.append(z)
        current = y.Record(torch.tensor(settings), torch.stack(points))
        logs = y.likelihood(current.pair, est, current.setting).log().sum(0)
        if "old" not in stopped and (n == 32 or y.adapt(current, est, n).max() >= 0.98):
            stopped["old"] = current
        if "new" not in stopped and (n == 32 or passed(logs)):
            stopped["new"] = current
    return stopped, current


def evaluate(ep, frame, table, est, stops, full, t):
    arms, meta = m.evaluate(ep, frame, table, est, stops["new"], full)
    belief, receipt, _ = y.inspect(ep, frame, table)
    old = stops["old"]
    prob = y.adapt(old, est, len(old.setting))
    arms["old"] = (
        c.read(y.joint(ep.data, frame, table, belief, est, prob), receipt).score > 0
    )
    return m.grade(arms, meta, t)


def counts(values):
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
        "max": max(values),
    }


def study(seeds, mode, angle):
    rows = {label: [] for label in c.LABELS}
    wires = []
    for seed in seeds:
        axes, frame, table, _ = c.w.train(seed, angle)
        vector = 1.5 * i.direction(seed, axes)
        est, _ = m.calibrate(seed, axes, frame, table, vector)
        stops, full = sample(m.Tool(seed, vector, mode), est)
        batch = []
        for j, label in enumerate(c.LABELS):
            ep, t = y.task(seed, j, axes, frame, table, vector, False, mode)
            row = evaluate(ep, frame, table, est, stops, full, t)
            rows[label].append(row)
            batch.append(row)
        wires.append(
            {
                "seed": seed,
                "weighted": i.weighted(batch),
                "checks": {k: len(s.setting) for k, s in stops.items()},
                "identified": {
                    k: int(y.adapt(s, est, len(s.setting)).argmax() == mode)
                    for k, s in stops.items()
                },
            }
        )
    costs = {k: counts([w["checks"][k] for w in wires]) for k in ("old", "new")}
    ids = {k: sum(w["identified"][k] for w in wires) for k in costs}
    by_law = {k: c.aggregate(v) for k, v in rows.items()}
    scores = i.weighted(list(by_law.values()))
    total = c.aggregate(list(by_law.values()))

    def margin(k, metric):
        diff = scores["early"][metric] - scores[k][metric]
        best = max(
            w["weighted"]["early"][metric] - w["weighted"][k][metric] for w in wires
        )
        n = 512 if metric == "correct" else 256
        return {
            "difference": diff / (n * len(wires)),
            "min_leave": (diff - best) / (n * (len(wires) - 1)),
        }

    comp = {
        k: {metric: margin(k, metric) for metric in ("correct", "pairs")}
        for k in scores
    }
    cost_ok = costs["new"]["mean"] < 16 and ids["new"] >= 19
    accurate = all(min(z.values()) >= -0.005 for z in comp["full"].values())
    reference = ("ignore", "trust", "ignore")[mode]
    transfer = (
        comp["ignore"]["correct"]["difference"] >= -0.001
        if mode == 2
        else all(v["min_leave"] > 0 for v in comp[reference].values())
    )
    return {
        "wires": wires,
        "angle": angle,
        "raw": total,
        "scores": scores,
        "by_law": by_law,
        "costs": costs,
        "ids": ids,
        "comp": comp,
        "accurate": accurate,
        "transfer": transfer,
        "restored": True,
        "passed": cost_ok and accurate and transfer and total["read"] < total["n"],
    }


def run(start, angle):
    return {
        label: study(range(a, a + 20), mode, angle)
        for mode, label in enumerate(m.SEEDS)
        for a in [start + 300 * mode]
    }


if __name__ == "__main__":
    print(json.dumps(run(START, 25), sort_keys=True, separators=(",", ":")))
