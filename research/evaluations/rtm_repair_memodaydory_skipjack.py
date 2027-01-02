"""SKIPJACK. Infer whether sensor and execution reliability drift together."""

import json

import rtm_repair_memodaydory_pompano as p
import torch

a, s, o, D, N, FUTURE = p.a, p.s, p.o, p.D, p.N, p.FUTURE
K = ("adaptive", "direct", "coupled", "separate", "reset", "history")
A = (14, 2, 15, 14)
B = (10, 6, 6, 9)
# Joint chain AA/BB then factorized AA/AB/BA/BB.
INDEX = [0, 3, 0, 1, 2, 3]
TRANSITION = torch.block_diag(p.FLIP, p.CROSS)


def initial():
    prior = torch.tensor([0.25, 0.25, 0.125, 0.125, 0.125, 0.125], dtype=D).repeat(N, 1)
    prior[2, 2:] = 0
    prior[2, :2] = 0.5
    prior[3, :2] = 0
    prior[3, 2:] = 0.25
    return prior


def update(prior, logs):
    logs = logs[:, INDEX]
    delta = logs - logs.amax(1, keepdim=True)
    w = delta.clamp_min(-30).exp()
    out = prior * w
    key = torch.eye(2, dtype=D)[None, :, None].expand(1, 2, 3, 2)
    z = s.advance(
        prior[:1].reshape(1, 3, 2, 1),
        torch.zeros((1, 3), dtype=D),
        1 - w[0].view(3, 2).T[None],
        key,
        torch.zeros((1, 2, 3, 1), dtype=D),
    )
    out[0] = z.flatten()
    mass = out.sum(1, keepdim=True)
    if not (mass > 0).all():
        raise ArithmeticError("zero posterior")
    return out / mass, int((delta[0] < -30).any())


def move(history, post):
    prior = post @ TRANSITION
    for piece in (prior[4, :2], prior[4, 2:]):
        piece.mul_(0.5 / piece.sum())
    prior[5] = history[5] @ TRANSITION
    return prior


def step(tables, logs, prior, dev):
    n = tables.size(1)
    hist, c1 = update(prior, logs.sum(1).expand(N, -1))
    weight = hist[:, 2:].clone()
    weight[:, [0, 3]] += hist[:, :2]
    joint, arm, first, ties = o.policy(tables, weight, dev.first[:n])
    mask = a.types(dev.first) == first[:, None]
    selected = joint[torch.arange(n * N), arm, (first < 0).long()]
    # Freeze all branches before the device responds, for subsequent integration.
    votes = (selected * mask[:, None]) @ FUTURE.to(D).T
    decisions = torch.where(votes >= -o.TOL, 1, -1)
    reply = dev.respond(arm, first)
    later = dev.later()
    later_id = ((later < 0) * torch.tensor([4, 2, 1])).sum(1)
    answer = decisions[torch.arange(n * N), reply.code, later_id]
    prediction = torch.stack((first, answer), 1)
    hits = prediction == dev.answers()
    chance = tables[
        :, torch.arange(n).repeat(N), arm, (first < 0).long(), reply.code
    ].sum(-1)
    if not (chance > 0).all():
        raise ArithmeticError("zero likelihood")
    post, c2 = update(hist, chance.log().reshape(4, N, n).sum(-1).T)
    info = {
        "separate": float(post[0, 2:].sum()),
        "prob": post[0].tolist(),
        "clipped": c1 + c2,
        "choice_ties": ties,
        "error": float((post[0] - post[1]).abs().max()),
    }
    batch = o.Batch(
        move(hist, post),
        info,
        arm.view(N, n),
        prediction.view(N, n, 2),
        hits.view(N, n, 2),
    )
    return batch, decisions.view(N, n, 4, 8)


def metric(batches, expected):
    scores = dict(zip(K, o.metrics(batches).values(), strict=True))
    for i, k in enumerate(K):
        scores[k]["epair"] = float(expected[i])
        scores[k]["enet"] = float(expected[i]) - scores[k]["fee256"] / 256
    return {"arms": scores}


def stream(plan, middle, lengths=(6, 20, 6), width=16):
    fit = p.combinations(
        a.calibrate(plan["old"], A), a.calibrate(plan["alternative"], B)
    )
    prior = initial()
    all_batches = []
    evaluations = []
    phases = {}
    for seed, rates, count, tag in zip(
        plan["parts"], (A, middle, A), lengths, o.PHASES, strict=True
    ):
        device = a.Device(rates, seed, count * width)
        tables, logs = map(
            torch.stack,
            zip(*(o.likelihood(device.ledger, f) for f in fit), strict=True),
        )
        decisions = []
        for i in range(count):
            ix = slice(i * width, (i + 1) * width)
            b, policy = step(tables[:, ix], logs[:, ix], prior, o.simulator(device, ix))
            decisions.append(policy)
            all_batches.append(b)
            prior = b.prior
        law = a.expand(a.evidence(device.ledger, rates), rates)
        expected = p.integrate(law, device.first, all_batches[-count:], decisions)
        phases[tag] = metric(all_batches[-count:], expected)
        evaluations.append(expected)
    return {
        "seeds": plan,
        "fit": fit,
        "phases": phases,
        **metric(all_batches, torch.stack(evaluations).sum(0)),
        "trace": [b.stats for b in all_batches],
    }


def report(rows):
    totals = a.summarize(rows, "adaptive")
    for name, d in totals.items():
        for key in ("epair", "enet"):
            delta = [r["arms"]["adaptive"][key] - r["arms"][name][key] for r in rows]
            d[key + "_gap"] = sum(delta)
            d[key + "_loo"] = sum(delta) - max(delta)
            d[key + "_wins"] = sum(x > 1e-10 for x in delta)
    trace = [t for r in rows for t in r["trace"]]
    return {
        "summary": totals,
        "count": len(rows),
        "separate": [
            sum(t["separate"] for t in b) / len(b)
            for b in zip(*(r["trace"] for r in rows), strict=True)
        ],
        "passed": all(
            min(totals[name][k] for k in ("enet_gap", "enet_loo", "pair_gap")) > 1e-10
            for name in ("coupled", "separate", "reset")
        ),
        "direct_error": max(t["error"] for t in trace),
        "clips": sum(t["clipped"] for t in trace),
    }


if __name__ == "__main__":
    seeds = o.seeds(2407001, 40)
    torch.set_num_threads(1)
    names = ("stable", "inspection", "history_change", "both")
    result = {}
    all_rows = []
    for i, (name, rates) in enumerate(zip(names, p.combinations(A, B), strict=True)):
        rows = [stream(z, rates) for z in seeds[10 * i : 10 * i + 10]]
        result[name] = {"rows": rows, **report(rows)}
        all_rows.extend(rows)
    result["overall"] = report(all_rows)
    result["note"] = (
        "Conditional expected counts integrate the current reply and later question given realized earlier history. Gaps, wins and fixes favor adaptive. Calibration and control rates are shared; fresh histories, wiring and observations are used. The third and fourth strategies use only coupled and only separate states respectively. Reset preserves within-model beliefs. Logical auxiliary columns are tested without backbone inference."
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
