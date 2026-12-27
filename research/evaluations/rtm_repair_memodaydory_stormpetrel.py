"""STORMPETREL. Stop marker projections in stages, then condition the first mixer."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_grassquit as q
import torch
from rtm_repair_memodaydory_grassquit import c, i, m, y
from rtm_repair_memodaydory_rosella import take

g = c.g
KEYS = ("write", "raw", "reverse", "output", "product")
START = 14103701


class Choice(NamedTuple):
    first: torch.Tensor
    active: torch.Tensor
    decision: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    w: torch.Tensor


def select(x, est, prob, votes):
    u = votes.sum(1)
    v = votes[:, 1] - votes[:, 0]
    mass = prob[:2].sum()
    r = (prob[0] - prob[1]) / mass if mass > 0 else mass
    guard = 1e-10 * (1 + votes.abs().sum(1))
    first = u.abs() <= (v * r).abs() + guard
    p = x[first, 0] @ est
    decision = u > 0
    active = first.clone()
    second = u[first].abs() <= (v[first] * r * p.tanh()).abs() + guard[first]
    active[first] = second
    p = p[second]
    z = x[active, 1] @ est
    present = mass * (-(est @ est)).exp() * p.cosh() * z.cosh()
    w = present / (present + prob[2])
    a = p.tanh()
    b = r * z.tanh()
    decision[active] = (u[active] + v[active] * a * b * w) > 0
    return Choice(first, active, decision, a, b, w)


def features(net, frame, x, choice, reading, votes, backend):
    u = frame.shared
    a, b = choice.a, choice.b
    h = {}
    trace = []
    for k in KEYS[:4]:
        tokens = x
        if k in ("write", "reverse"):
            coords = torch.stack((a, b if k == "write" else -b), 1)
            tokens = x + (coords - g.dot(x, u))[:, :, None] * u
        first, past = g.step(net, tokens[:, 0], backend, 4)
        second, _ = g.step(net, tokens[:, 1], backend, 4, past)
        if k in ("write", "reverse"):
            second = (
                second
                + (2 * reading.score + reading.source - g.dot(second, u))[:, None] * u
            )
        last = net.layer(second[:, None], 1)[:, 0]
        if k == "output":
            last = torch.cat(
                (last, torch.stack((a, b, reading.score, reading.source), 1)), 1
            )
        h[k] = last
        trace.extend((tokens, first, second, last))
    normalized = votes / votes.abs().sum(1, keepdim=True).clamp_min(1e-15)
    left, right = normalized.unbind(1)
    h["product"] = torch.stack(
        (
            left,
            right,
            a,
            b,
            a * b,
            a * b * choice.w,
            (right - left) * a * b * choice.w,
            reading.score,
            reading.source,
        ),
        1,
    )
    return h, trace


def inputs(ep, frame, table):
    belief, receipt, base = y.inspect(ep, frame, table)
    v = m.votes(ep.data, frame, table, belief, receipt)
    return belief, receipt, base, v


def routed(ep, net, frame, table, est, prob, observation, backend):
    belief, receipt, _, v = observation
    choice = select(ep.data.x, est, prob, v)
    mask = choice.active
    data = take(ep.data, mask)
    plan = y.joint(data, frame, table, belief, est, prob)
    reading = c.read(plan, receipt[mask])
    assert torch.equal(reading.score > 0, choice.decision[mask])
    if len(data.x):
        h, trace = features(net, frame, data.x, choice, reading, v[mask], backend)
    else:
        h = {
            k: v.new_empty((0, d)) for k, d in zip(KEYS, (8, 8, 8, 12, 9), strict=True)
        }
        trace = []
    return choice, reading, h, trace


def fit(seed, axes, frame, table, vector, est, net):
    rows = {k: [] for k in KEYS}
    targets = []
    for j in range(8):
        ep, t = y.task(seed, j, axes, frame, table, vector, True, 0)
        choice, reading, h, _ = routed(
            ep, net, frame, table, est, y.KNOWN[0], inputs(ep, frame, table), g.mat_step
        )
        for k, f in h.items():
            rows[k].append(f)
        targets.append(2 * t.y[choice.active].double() - 1 - reading.score)
    target = torch.cat(targets)
    return {k: c.ridge(torch.cat(f), target) for k, f in rows.items()}, len(target)


def evaluate(ep, frame, table, record, est, net, weights):
    obs = inputs(ep, frame, table)
    belief, receipt, _, v = obs

    def run(log, backend=g.mat_step):
        prob = y.adapt(log, est, len(log.setting))
        choice, reading, h, trace = routed(
            ep, net, frame, table, est, prob, obs, backend
        )
        answers = {"direct": choice.decision}
        scores = []
        for k, f in h.items():
            score = reading.score + c.w.b.design(f) @ weights[k]
            scores.append(score)
            answer = choice.decision.clone()
            answer[choice.active] = score > 0
            answers[k] = answer
        return choice, (prob, *choice, *reading, *trace, *scores), answers

    choice, good, pred = run(record)
    _, bad, damaged = run(m.corrupt(record))
    _, fixed, repaired = run(record)
    _, undo, withdrawn = run(m.corrupt(record))
    _, replay, again = run(record)
    assert (
        c.w.b.restored(good, fixed)
        and c.w.b.restored(bad, undo)
        and c.w.b.restored(good, replay)
    )
    assert all(
        torch.equal(pred[k], repaired[k])
        and torch.equal(pred[k], again[k])
        and torch.equal(withdrawn[k], damaged[k])
        for k in pred
    )
    _, alternative, other = run(record, g.expansion)
    error = max(
        (a - b).abs().max().item()
        for a, b in zip(good, alternative, strict=True)
        if a.numel() and a.dtype == g.D
    )
    assert error < 1e-9 and all(torch.equal(pred[k], other[k]) for k in pred)
    pred["expanded"] = other["write"]
    # Compare against a dense likelihood enumeration only after making decisions.
    dense = c.read(y.joint(ep.data, frame, table, belief, est, good[0]), receipt)
    assert torch.equal(choice.decision, dense.score > 0)
    _, old = m.selective(ep.data, est, good[0], v)
    return pred, {
        "n": len(receipt),
        "queries": int((receipt != 0).sum()),
        "previous": 2 * int(old.sum()),
        "first": int(choice.first.sum()),
        "second": int(choice.active.sum()),
        "max_error": error,
        "changed": int((pred["write"] != damaged["write"]).sum()),
        "changed_selection": int((choice.active != bad[2]).sum()),
    }


def grade(pred, meta, t):
    arms = {}

    def pair(v):
        return (v == t.y).long().reshape(-1, 2).sum(1)

    candidate = pair(pred["write"])
    for k, v in pred.items():
        matched = pair(v)
        arms[k] = {
            "correct": int(matched.sum()),
            "pairs": int((matched == 2).sum()),
            "vs_write": c.w.b.contrast(v, pred["write"], t.y, torch.ones_like(v)),
            "correct_delta": {"best_delta": int((candidate - matched).max())},
            "pairs_delta": {
                "best_delta": int(
                    ((candidate == 2).long() - (matched == 2).long()).max()
                )
            },
        }
    return {**meta, "arms": arms}


def study(start, mode):
    rows = {label: [] for label in c.LABELS}
    wires = []
    for seed in range(start, start + 12):
        axes, frame, table, _ = c.w.train(seed, 35)
        vector = 1.5 * i.direction(seed, axes)
        est, _ = m.calibrate(seed, axes, frame, table, vector)
        net = g.Dory(*g.fixture(seed, rows=1, length=2)[:2], g.recurrent)
        weights, n = fit(seed, axes, frame, table, vector, est, net)
        # Stop the live branch once the boundary is reached.
        tool = m.Tool(seed, vector, mode)
        settings = []
        pairs = []
        for _ in range(32):
            a, z = tool()
            settings.append(a)
            pairs.append(z)
            record = y.Record(torch.tensor(settings), torch.stack(pairs))
            if q.passed(y.likelihood(record.pair, est, record.setting).log().sum(0)):
                break
        batch = []
        for j, label in enumerate(c.LABELS):
            ep, t = y.task(seed, j, axes, frame, table, vector, False, mode)
            row = grade(*evaluate(ep, frame, table, record, est, net, weights), t)
            rows[label].append(row)
            batch.append(row)
        wires.append(
            {
                "seed": seed,
                "weighted": i.weighted(batch),
                "checks": tool.n,
                "training": n,
            }
        )
    by_law = {k: c.aggregate(v) for k, v in rows.items()}
    scores = i.weighted(list(by_law.values()))
    total = c.aggregate(list(by_law.values()))

    def margin(k, metric):
        delta = scores["write"][metric] - scores[k][metric]
        v = [w["weighted"]["write"][metric] - w["weighted"][k][metric] for w in wires]
        return {
            "delta": delta,
            "wins": sum(x > 0 for x in v),
            "min_leave_wiring": delta - max(v),
            "min_leave_pair": delta
            - max(
                float(p) * row["arms"][k][metric + "_delta"]["best_delta"]
                for p, row in zip(c.PRIOR, by_law.values(), strict=True)
            ),
        }

    comp = {
        k: {metric: margin(k, metric) for metric in ("correct", "pairs")}
        for k in scores
        if k != "write"
    }
    return {
        "wires": wires,
        "by_law": by_law,
        "scores": scores,
        "raw": total,
        "margins": comp,
        "restored": True,
        "write_pass": all(
            z["min_leave_pair"] > 0 and z["min_leave_wiring"] > 0
            for d in comp.values()
            for z in d.values()
        ),
        "skip_pass": total["first"] + total["second"] < total["previous"],
        "mismatches": 0,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {name: study(START + 300 * j, j) for j, name in enumerate(m.SEEDS)},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
