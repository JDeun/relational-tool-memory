"""POMPANO. Separate changes in sensors and tool verification reliability."""

import json

import rtm_repair_memodaydory_opah as o
import torch

a, s, D = o.a, o.s, o.D
K = ("cross", "direct", "coupled", "fixed", "history", "hard")
A = (15, 2, 14, 15)
B = (11, 7, 5, 10)
N = len(K)
assert N == o.N
FLIP = torch.tensor([[15, 1], [1, 15]], dtype=D) / 16
CROSS = torch.kron(FLIP, FLIP)
FUTURE = a.types(a.CUBE)


def combinations(x, y):
    return [j[:2] + k[2:] for j in (x, y) for k in (x, y)]


def initial():
    prior = torch.full((N, 4), 0.25, dtype=D)
    prior[2] = torch.tensor([0.5, 0, 0, 0.5])
    prior[3] = torch.tensor([1, 0, 0, 0])
    return prior


def update(prior, logs):
    delta = logs - logs.amax(1, keepdim=True)
    w = delta.clamp_min(-30).exp()
    out = prior * w
    key = torch.eye(2, dtype=D)[None, :, None].expand(1, 2, 2, 2)
    z = s.advance(
        prior[:1].reshape(1, 2, 2, 1),
        torch.zeros((1, 2), dtype=D),
        1 - w[0].view(2, 2).T[None],
        key,
        torch.zeros((1, 2, 2, 1), dtype=D),
    )
    out[0] = z.flatten()
    mass = out.sum(1, keepdim=True)
    if not (mass > 0).all():
        raise ArithmeticError("unreachable evidence")
    return out / mass, int((delta[0] < -30).any())


def move(history, post):
    prior = post @ CROSS
    prior[2] = 0
    prior[2, [0, 3]] = post[2, [0, 3]] @ FLIP
    prior[3] = torch.tensor([1, 0, 0, 0])
    prior[4] = history[4] @ CROSS
    return prior


def step(tables, logs, prior, dev):
    n = tables.size(1)
    hist, c1 = update(prior, logs.sum(1).expand(N, -1))
    weight = hist.clone()
    weight[5] = 0
    weight[5, hist[5].argmax()] = 1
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


def integrate(law, x, batches, policies):
    # This evaluation is separate from rollout. It cannot affect the next batch.
    arm = torch.cat([b.actions for b in batches], 1)
    first = torch.cat([b.predictions[:, :, 0] for b in batches], 1)
    eligible = a.types(x)[None] == first[:, :, None]
    truth = law[torch.arange(len(x))[None], arm, (first < 0).long()]

    signed = torch.cat(policies, 1)[..., None] == FUTURE
    weight = truth * eligible[:, :, None]
    num = (weight[:, :, :, None] * signed).sum((2, 3, 4))
    den = law[:, 0, 0].sum((1, 2)) * 8
    return (num.double() / den).sum(1)


def metric(batches, expected):
    scores = dict(zip(K, o.metrics(batches).values(), strict=True))
    for i, k in enumerate(K):
        scores[k]["epair"] = float(expected[i])
        scores[k]["enet"] = float(expected[i]) - scores[k]["fee256"] / 256
    return {"arms": scores}


def stream(plan, middle, lengths=(8, 16, 8), width=16):
    fit = combinations(a.calibrate(plan["old"], A), a.calibrate(plan["alternative"], B))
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
        expected = integrate(law, device.first, all_batches[-count:], decisions)
        phases[tag] = metric(all_batches[-count:], expected)
        evaluations.append(expected)
    return {
        "seeds": plan,
        "fit": fit,
        "phases": phases,
        **metric(all_batches, torch.stack(evaluations).sum(0)),
        "trace": [b.stats for b in all_batches],
    }


def summary(rows):
    report = a.summarize(rows, "cross")
    for name, totals in report.items():
        for key in ("epair", "enet"):
            delta = [r["arms"]["cross"][key] - r["arms"][name][key] for r in rows]

            totals[key + "_gap"] = sum(delta)
            totals[key + "_loo"] = sum(delta) - max(delta)
            totals[key + "_wins"] = sum(d > 1e-10 for d in delta)
    return report


def study(rows):
    totals = summary(rows)
    trace = [t for r in rows for t in r["trace"]]
    return {
        "rows": rows,
        "summary": totals,
        "phases": {k: summary([r["phases"][k] for r in rows]) for k in o.PHASES},
        "passed": min(
            totals["coupled"][k] for k in ("enet_gap", "enet_loo", "pair_gap")
        )
        > 1e-10,
        "clipped": sum(t["clipped"] for t in trace),
        "direct_max_error": max(t["error"] for t in trace),
    }


if __name__ == "__main__":
    seeds = o.seeds(2406001, 40)
    torch.set_num_threads(1)
    names = ("stable", "inspection", "history_change", "both")
    result = {
        name: study([stream(p, rates) for p in seeds[10 * i : 10 * i + 10]])
        for i, (name, rates) in enumerate(zip(names, combinations(A, B), strict=True))
    }
    result["note"] = (
        "Per stream, prior calibration is shared across policies. Test regimes AA, AB, BA and BB have changes only in the middle phase. Epair and enet are expected counts and count-equivalents conditional on the histories actually reached, integrating only current outcomes. Positive gaps and fixes favor cross, LOO omits one stream. The recurrence uses two auxiliary heads, no backbone inference. Tolerance 1e-12 for action and answer, 1e-10 for expected win. Only cross updates are checked for clipping."
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
