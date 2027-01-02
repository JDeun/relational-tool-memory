"""FILEFISH. Break ties in one-step accuracy by information about the whole table."""

import json

import rtm_repair_memodaydory_snakehead as s
import torch

rf = s.rf
PRIMARY = "mix_gain_info"
POLICIES = ("gain", "info", "gain_info", "info_gain")


def choose(state, counts, policy):
    mask = torch.ones_like(state.mean, dtype=torch.bool)
    scores = {"gain": state.gain, "info": -state.mean.abs()}
    for item in policy.split("_"):
        v = scores[item]
        mask &= v >= v.masked_fill(~mask, -torch.inf).amax(1, keepdim=True) - s.EPS
    return (counts.sum(2).masked_fill(~mask, 10**8)).argmin(1)


def run(data, rule, policy):
    n, h = data.questions.shape
    rows = torch.arange(n)
    counts = torch.zeros(n, 8, 2, dtype=torch.long)
    changed = torch.zeros(n, dtype=torch.long)
    zero = torch.zeros_like(changed)
    replies = []
    acts = []
    candidate = rule + "_" + policy == PRIMARY
    state = s.narrow(counts, data.p, rule)
    for i in range(h):
        a = choose(state, counts, policy)
        if candidate:
            ref = s.wide(s.full(counts, data.p, rule))
            if not torch.equal(a, choose(ref, counts, policy)):
                raise ArithmeticError("direct command")
        if policy == "gain_info":
            diff = a != choose(state, counts, "gain")
            changed += diff
            zero += diff & (state.gain.amax(1) <= s.EPS)
        acts.append(a)
        y = rf.observe(data, i, a)
        counts[rows, a, (y > 0).long()] += 1
        state = s.narrow(counts, data.p, rule)
        if candidate:
            expanded = s.wide(s.full(counts, data.p, rule))
            if not torch.equal(rf.sign(state.mean), rf.sign(expanded.mean)):
                raise ArithmeticError("direct answers")
        replies.append(rf.sign(state.mean[rows, data.questions[:, i]]))

    w = s.full(counts, data.p, rule)
    return {
        "actions": torch.stack(acts, 1),
        "replies": torch.stack(replies, 1),
        "map": s.top(w),
        "group": s.top(w @ s.CLASSES),
        "vote": rf.sign(state.mean),
        "changed": changed,
        "zero": zero,
    }


def grade(data, logs):
    target = data.truth.gather(1, data.questions)
    index = (data.truth @ rf.TABLE.T).argmax(1)
    family = s.CLASSES[index].argmax(1)
    ref = logs[PRIMARY]["replies"] == target
    result = {}
    for key, t in logs.items():
        hit = t["replies"] == target
        metrics = {
            "hits": hit.sum(1),
            "fixed": (ref & ~hit).sum(1),
            "lost": (~ref & hit).sum(1),
            "complete": (t["vote"] == data.truth).all(1),
            "map": t["map"] == index,
            "family": t["group"] == family,
            "changed": t["changed"],
            "zero": t["zero"],
            "vs_info": (
                t["actions"] != logs[key.split("_")[0] + "_info"]["actions"]
            ).sum(1),
        }
        result[key] = {
            name: {k: v[mask].sum().item() for k, v in metrics.items()}
            for name, mask in [("all", family >= 0)]
            + [(label, family == i) for i, label in enumerate(rf.LABELS)]
        }
    return result


def study(env, size, horizon, cal):
    data = rf.make(env, size, horizon, cal)
    logs = {r + "_" + k: run(data, r, k) for r in ("mix", "free") for k in POLICIES}
    return {"seeds": env, "metrics": grade(data, logs)}


def combine(rows, group):
    totals = {}
    for k in rows[0]["metrics"]:
        metrics = [r["metrics"][k][group] for r in rows]
        agg = {v: sum(t[v] for t in metrics) for v in metrics[0]}
        diff = [
            r["metrics"][PRIMARY][group]["hits"] - m["hits"]
            for r, m in zip(rows, metrics, strict=True)
        ]

        agg["loo"] = sum(diff) - max(diff)
        totals[k] = agg
    return totals


def report(base, size, horizon, cal):
    rows = [study(e, size, horizon, cal) for e in rf.schedule(base)]
    groups = {g: combine(rows, g) for g in ("all", *rf.LABELS)}
    t = groups["all"]
    return {
        "rows": rows,
        "groups": groups,
        "size_per_group": size,
        "steps": horizon,
        "calibration": cal,
        "passes": all(
            t[PRIMARY]["hits"] > t[k]["hits"]
            and t[k]["loo"] > 0
            and t[PRIMARY]["complete"] >= t[k]["complete"]
            for k in ("mix_gain", "mix_info")
        ),
        "note": "Fixed, lost and leave-one-environment minimum compare mix_gain_info to each arm. Changed and zero count interventions of the information tie break at gain_info histories. vs_info compares actual trajectories at the same time index. The direct posterior is checked for the primary candidate.",
    }


def emit(*args):
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(*args), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    emit(2706001, 40, 40, 224)
