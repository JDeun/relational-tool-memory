"""OPAH. Detect changes with past receipts and the responses actually purchased."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_amberjack as a
import rtm_repair_memodaydory_slate as s
import torch

D = torch.float64
K = ("native", "direct", "fixed", "reset", "history", "persist")
N = len(K)
NOVEL = (12, 2, 6, 10)
PHASES = ("initial", "middle", "return")
TOL = 1e-12
WIDTH = 16


def seeds(base, streams=36):
    plan = []
    for b in range(base, base + 25 * streams, 25):
        pieces = [
            dict(zip(("wire", "past", "query", "device"), range(j, j + 4), strict=True))
            for j in (b + 2, b + 6, b + 10)
        ]
        plan.append({"old": b, "alternative": b + 1, "parts": pieces})
    slots = [
        k
        for row in plan
        for k in (
            row["old"],
            row["alternative"],
            *(v for p in row["parts"] for v in p.values()),
        )
    ]
    if len(slots) != len(set(slots)) or not all(base <= k < base + 1000 for k in slots):
        raise ValueError("seed plan")
    return plan


def uniform():
    return torch.full((N, 2), 0.5, dtype=D)


def conditioned(prior, loglike):
    """Center and clip both implementations identically before applying the delta rule."""
    delta = loglike - loglike.amax(-1, keepdim=True)
    weight = delta.clamp_min(-30).exp()
    direct = prior * weight
    key = torch.eye(2, dtype=D)[None, :, None]
    stepped = s.advance(
        prior[0].reshape(1, 1, 2, 1),
        torch.zeros(1, 1, dtype=D),
        1 - weight[:1],
        key,
        torch.zeros(1, 2, 1, 1, dtype=D),
    )
    stepped = stepped.reshape(2)
    error = float((stepped - direct[0]).abs().max())
    both = torch.cat((stepped[None], direct[1:]))
    posterior = both / both.sum(-1, keepdim=True)

    if not torch.isfinite(posterior).all():
        raise ArithmeticError("nonfinite belief")
    return posterior, error, int((delta[0] < -30).any())


def next_prior(history, reply):
    prior = reply * (14 / 16) + 1 / 16
    prior[2] = torch.tensor([1, 0])
    prior[3] = 0.5
    prior[4] = history[4] * (14 / 16) + 1 / 16
    prior[5] = reply[5]
    return prior


def likelihood(log, fit):
    w = a.expand(a.evidence(log, fit), fit).double()
    mass = w[:, 0, 0].sum((1, 2))
    return w / mass[:, None, None, None, None], mass.log()


def policy(table, belief, x):
    # Per row, conditional on this tool's own past. The posterior already includes its history.
    n = len(x)
    mixed = (belief @ table.flatten(1)).reshape(N * n, 8, 2, 4, 6)
    eligible = mixed * (
        a.types(x).repeat(N, 1)[:, None, None, None]
        == a.SIGN[None, None, :, None, None]
    )
    values = a.reduced(eligible).sum(-1) / 4 - a.COST[None, :, None] / 256
    best = values.flatten(1).amax(1)
    near = values.flatten(1) >= best[:, None] - TOL
    index = near.long().argmax(1)
    return mixed, index // 2, a.SIGN[index % 2], int((near[:n].sum(-1) > 1).sum())


def simulator(full, ix):
    """Paired exogenous draws. Each row will see just one selected reply."""
    dev = object.__new__(a.Device)
    for k in ("r", "p", "q", "m"):
        setattr(dev, k, getattr(full, k))
    for k in ("role", "swaps", "repeat", "first", "_later", "noise"):
        z = getattr(full, k)[ix]
        setattr(dev, k, z.repeat(N, *([1] * (z.ndim - 1))))
    dev.used = False
    return dev


class Batch(NamedTuple):
    prior: torch.Tensor
    stats: dict
    actions: torch.Tensor
    predictions: torch.Tensor
    hit: torch.Tensor


def step(table, logs, prior, dev):
    n = table.size(1)
    history, err0, clip0 = conditioned(prior, logs.sum(1).expand(N, -1))
    joint, arm, first, ties = policy(table, history, dev.first[:n])
    result = dev.respond(arm, first)
    selected = a.after(joint, result)
    later = dev.later()
    signs = a.types(later)
    eligible = selected * (a.types(dev.first) == first[:, None])
    gap = (eligible * signs).sum(-1)
    second = torch.where(gap >= -TOL, 1, -1)
    # Only the chosen (action, first answer, report) affects the environment update.
    likelihood = table[
        :, torch.arange(n).repeat(N), arm, (first < 0).long(), result.code
    ].sum(-1)
    if not (likelihood > 0).all():
        raise ArithmeticError("impossible observation")
    selected_log = likelihood.log().reshape(2, N, n).sum(-1).T
    reply, err1, clip1 = conditioned(history, selected_log)
    future = next_prior(history, reply)
    log = {
        "choice_ties": ties,
        "answer_ties": int((gap[:n].abs() <= TOL).sum()),
        "clipped": clip0 + clip1,
        "before": float(prior[0, 1]),
        "history": float(history[0, 1]),
        "updated": float(reply[0, 1]),
        "future": float(future[0, 1]),
        "abs": max(err0, err1),
        "gap": float((reply[0] - reply[1]).abs().max()),
    }
    predicted = torch.stack([first, second], 1)
    hit = predicted == dev.answers()
    return Batch(
        future, log, arm.view(N, n), predicted.view(N, n, 2), hit.view(N, n, 2)
    )


def metrics(batches):
    action = torch.cat([b.actions for b in batches], 1)
    hit = torch.cat([b.hit for b in batches], 1)
    pred = torch.cat([b.predictions for b in batches], 1)
    out = {}
    for i, k in enumerate(K):
        rec = a.metrics(hit[i], hit[0], action[i])
        rec["different_action"] = int((action[i] != action[0]).sum())
        rec["different_answers"] = int((pred[i] != pred[0]).any(-1).sum())
        for j, label in enumerate(a.ACTIONS):
            rec[label] = int((action[i] == j).sum())
        out[k] = rec
    return out


def stream(plan, middle, lengths=(8, 16, 8), width=WIDTH):
    fits = [
        a.calibrate(plan["old"], a.BASIC),
        a.calibrate(plan["alternative"], a.SHIFT),
    ]
    prior = uniform()
    prior[2] = torch.tensor([1, 0])
    batches = []
    phases = {}
    blocks = (a.BASIC, middle, a.BASIC)
    for seed, rates, count, tag in zip(
        plan["parts"], blocks, lengths, PHASES, strict=True
    ):
        device = a.Device(rates, seed, count * width)
        tables, logs = map(
            torch.stack, zip(*(likelihood(device.ledger, f) for f in fits), strict=True)
        )
        for i in range(count):
            ix = slice(i * width, (i + 1) * width)
            batch = step(tables[:, ix], logs[:, ix], prior, simulator(device, ix))
            batches.append(batch)
            prior = batch.prior
        phases[tag] = {"arms": metrics(batches[-count:])}
    return {
        "seeds": plan,
        "fit": fits,
        "arms": metrics(batches),
        "phases": phases,
        "trace": [b.stats for b in batches],
    }


def pool(rows):
    summary = a.summarize(rows, "native")
    traces = [r["trace"] for r in rows]
    pooled = [
        {
            key: sum(d[key] for d in wave) / len(wave)
            for key in ("before", "history", "updated", "future")
        }
        for wave in zip(*traces, strict=True)
    ]
    groups = {
        tag: a.summarize([r["phases"][tag] for r in rows], "native") for tag in PHASES
    }

    all_steps = [step for trace in traces for step in trace]
    return {
        "rows": rows,
        "summary": summary,
        "averages": pooled,
        "phases": groups,
        "max_update_error": max(z["abs"] for z in all_steps),
        "max_direct_gap": max(z["gap"] for z in all_steps),
        **{
            k: sum(z[k] for z in all_steps)
            for k in ("choice_ties", "answer_ties", "clipped")
        },
        "passed": all(
            min(summary[name][key] for key in ("pair_gap", "net256_gap", "net256_loo"))
            > 0
            for name in K[2:]
        ),
        "direct_passed": min(
            summary["direct"][key] for key in ("pair_gap", "net256_gap", "net256_loo")
        )
        > 0,
    }


if __name__ == "__main__":
    plan = seeds(2405001)
    torch.set_num_threads(1)
    result = {
        tag: pool([stream(p, rates) for p in plan[i : i + 12]])
        for tag, rates, i in (
            ("stable", a.BASIC, 0),
            ("switch", a.SHIFT, 12),
            ("novel", NOVEL, 24),
        )
    }
    result["note"] = (
        "Each of 36 streams has its own calibration and 32 batches of 16 different tools. Scores and minimum leave-one-stream-out gains favor native. Traces give probability of alternative calibration. Clipped counts native updates with a centered log below -30. Native state is an auxiliary delta rule, no backbone inference is included. Absolute decision tolerance 1e-12. Counts use the same 1/256 purchase units as AMBERJACK. Source calibration is shared across strategies."
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
