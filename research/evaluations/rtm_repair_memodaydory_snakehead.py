"""SNAKEHEAD. A correct marginal vote need not identify a supported cause."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_ribbonfish as rf
import torch

D = rf.D
CLASSES = torch.stack((rf.OLD, rf.SHARED, rf.SINGLE, rf.OTHER), 1).to(D)
EXPANDED = (rf.TABLE[:, :, None] * rf.TABLE[:, None, :]).flatten(1)
SPARSE = EXPANDED[rf.OLD]
RULES = ("old", "free", "mix")
PRIMARY = "mix_gain"
EPS = rf.EPS


class State(NamedTuple):
    mean: torch.Tensor
    gain: torch.Tensor


def scores(m, c):
    return State(m, (0.75 * c.abs() - m.abs()[:, None, :]).clamp_min(0).sum(2) / 16)


def full(counts, p, rule):
    d = counts[:, :, 1] - counts[:, :, 0]
    agree = (d.to(D) @ rf.TABLE.T + d.abs().sum(1, keepdim=True)) / 2
    likelihood = 7.0**agree
    prior = torch.full(
        (256,), {"old": 0.0, "free": 1.0, "mix": 0.25}[rule] / 256, dtype=D
    )
    prior[rf.OLD] += {"old": 1.0, "free": 0.0, "mix": 0.75}[rule] * p
    w = likelihood * prior
    return w / w.sum(1, keepdim=True)


def wide(w):
    return scores(w @ rf.TABLE, (w @ EXPANDED).view(-1, 8, 8))


def narrow(counts, p, rule):
    d = (counts[:, :, 1] - counts[:, :, 0]).to(D)
    old = p * 7.0 ** ((d @ rf.PAST.T + d.abs().sum(1, keepdim=True)) / 2)
    u = old.sum(1, keepdim=True)
    v = 7.0 ** d.abs()
    z = ((v + 1) / 2).prod(1, keepdim=True)

    alpha = {"old": 1.0, "free": 0.0, "mix": 0.75}[rule]
    denom = alpha * u + (1 - alpha) * z
    a = alpha * old / denom
    b = (1 - alpha) * z / denom
    mf = d.sign() * (v - 1) / (v + 1)
    cf = mf[:, :, None] * mf[:, None, :]
    cf.diagonal(dim1=1, dim2=2).fill_(1)
    return scores(
        a @ rf.PAST + b * mf, (a @ SPARSE).view(-1, 8, 8) + b[:, :, None] * cf
    )


def top(x):
    return (x >= x.amax(1, keepdim=True) - EPS).int().argmax(1)


def choose(s, counts, policy):
    value = s.gain if policy == "gain" else -s.mean.abs()
    return torch.where(
        value >= value.amax(1, keepdim=True) - EPS, counts.sum(2), 10**8
    ).argmin(1)


def rebuild(events, n):
    counts = torch.zeros(n, 8, 2, dtype=torch.long)
    for a, b in events:
        counts[torch.arange(n), a, b] += 1
    return counts


def revise(counts, events, p):
    n = len(counts)
    rows = torch.arange(n)
    a, b = events[0]
    corrected = [(a, 1 - b)] + events[1:]
    originals = narrow(counts, p, "mix")
    c = counts.clone()
    snapshots = []
    for on in (True, False, True):
        c[rows, a, b] += -1 if on else 1
        c[rows, a, 1 - b] += 1 if on else -1
        new = rebuild(corrected if on else events, n)
        if not torch.equal(c, new):
            raise ArithmeticError("historical command changed")
        s = narrow(c, p, "mix")
        t = wide(full(new, p, "mix"))
        verify(s, t, c)
        snapshots.append((rf.sign(s.mean), choose(s, c, "gain")))

    base = (rf.sign(originals.mean), choose(originals, counts, "gain"))
    for before, after in ((base, snapshots[1]), (snapshots[0], snapshots[2])):
        if any(not torch.equal(i, j) for i, j in zip(before, after, strict=True)):
            raise ArithmeticError("restore failed")
    return {
        "verified": n,
        "correction_changes": int((base[0] != snapshots[0][0]).any(1).sum()),
        "new_commands": int((base[1] != snapshots[0][1]).sum()),
    }


def verify(s, t, counts):
    err = max(
        float((s.mean - t.mean).abs().max()), float((s.gain - t.gain).abs().max())
    )
    if err > EPS or not torch.equal(rf.sign(s.mean), rf.sign(t.mean)):
        raise ArithmeticError("expanded moments or votes differ")
    for k in ("uncertain", "gain"):
        if not torch.equal(choose(s, counts, k), choose(t, counts, k)):
            raise ArithmeticError("next inspection differs")
    return err


class Log(NamedTuple):
    replies: torch.Tensor
    checkpoints: dict
    unseen: torch.Tensor
    error: float
    edits: dict


def run(data, rule, policy):
    n, h = data.questions.shape
    counts = torch.zeros(n, 8, 2, dtype=torch.long)
    rows = torch.arange(n)
    events = []
    replies = []
    snaps = {}
    err = 0.0
    for i in range(h + 1):
        state = narrow(counts, data.p, rule)
        if rule == "mix":
            err = max(err, verify(state, wide(full(counts, data.p, rule)), counts))
        if i:
            replies.append(rf.sign(state.mean[rows, data.questions[:, i - 1]]))
        if i in (8, 24, h):
            snaps[i] = (rf.sign(state.mean), full(counts, data.p, rule))
        if i == h:
            break
        a = choose(state, counts, policy)
        b = (rf.observe(data, i, a) > 0).long()
        events.append((a, b))
        counts[rows, a, b] += 1

    edits = revise(counts, events, data.p) if rule + "_" + policy == PRIMARY else {}
    return Log(torch.stack(replies, 1), snaps, (counts.sum(2) == 0).sum(1), err, edits)


def grade(data, logs):
    target = data.truth.gather(1, data.questions)
    index = (data.truth @ rf.TABLE.T).argmax(1)
    family = CLASSES[index].argmax(1)
    ref = logs[PRIMARY].replies == target
    result = {}
    for key, log in logs.items():
        hit = log.replies == target
        metrics = {
            "hits": hit.sum(1),
            "fixed": (ref & ~hit).sum(1),
            "lost": (~ref & hit).sum(1),
            "unseen": log.unseen,
        }
        for i, (vote, w) in log.checkpoints.items():
            pred = top(w)
            complete = (vote == data.truth).all(1)
            mass = w.gather(1, pred[:, None]).squeeze(1)
            metrics.update(
                {
                    f"{k}{i}": v
                    for k, v in {
                        "complete": complete,
                        "map": pred == index,
                        "family": top(w @ CLASSES) == family,
                        "map_mass": mass,
                        "unsupported": complete
                        & (w.gather(1, index[:, None]).squeeze(1) == 0),
                        "mismatch": complete & (pred != index),
                    }.items()
                }
            )
        result[key] = {
            name: {k: v[mask].sum().item() for k, v in metrics.items()}
            for name, mask in [("all", family >= 0)]
            + [(s, family == i) for i, s in enumerate(rf.LABELS)]
        }
    return result


def study(env, size=48, horizon=48, cal=192):
    data = rf.make(env, size, horizon, cal)
    logs = {r + "_" + k: run(data, r, k) for r in RULES for k in ("uncertain", "gain")}
    return {
        "seeds": env,
        "audit": logs[PRIMARY].edits,
        "error": max(t.error for t in logs.values()),
        "metrics": grade(data, logs),
    }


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


def report():
    rows = [study(e) for e in rf.schedule(2703001)]
    return {
        "rows": rows,
        "groups": {g: combine(rows, g) for g in ("all", *rf.LABELS)},
        "audit": {k: sum(r["audit"][k] for r in rows) for k in rows[0]["audit"]},
        "max_error": max(r["error"] for r in rows),
        "note": "MAP mass is summed across tools. Fixed/lost and leave-one-environment minimum are for mix_gain minus the given rule. Unsupported and mismatch require all eight marginal votes to be correct.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(), sort_keys=True, allow_nan=False))
