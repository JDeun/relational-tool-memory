"""Fit a trust gate against completed training requests rather than sensor likelihood."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_pearldunefinch import (
    KINDS,
    a,
    b,
    c,
    d,
    h,
    m,
    paired,
    scenario,
)
from rtm_repair_memodaydory_pineislepipit import DT, INIT

SEEDS = range(268301001, 268301007)


def targets(traces):
    # Evaluate the fixed answer menu only on the completed training logs.
    locked = [[(row, dict(enumerate(row[4]))) for row, _ in trace] for trace in traces]
    assert all(len(trace) == 24 for trace in traces)
    cols = []
    for group in zip(*locked, strict=True):
        col = []
        for row, menu in group:
            _, service, _, mat, _, pool, _, _ = row
            assert not service.done and len(service.calls["same"]) == 2
            result = service.grade(menu)
            (correct,) = [i for i in range(4) if all(result[i])]
            y = pool[:, correct].reshape(2, 4)
            col.append((mat * y).sum(1) / mat.sum(1))
        cols.append(torch.tensor(np.stack(col), dtype=DT))
    return cols


def cost(data, prior, coef):
    state = (
        torch.tensor(b.start(prior), dtype=DT)
        .unsqueeze(0)
        .expand(len(data[0][0]), -1, -1, -1, -1, -1, -1)
    )
    loss = 0.0
    for ev, q, hazard, target in data:
        old = state[:, 0].flatten(1).sum(1)
        post = state * ev[:, None, None, None, None, None, :]
        mass = post.flatten(1).sum(1)
        post = post / mass[:, None, None, None, None, None, None]
        pred = post.reshape(len(ev), -1, 2).sum(1)
        prob = (pred * target).sum(1)
        loss = loss - torch.log(prob.clamp_min(1e-14)).mean()
        now = post[:, 0].flatten(1).sum(1)
        strength = (ev[:, 0] - ev[:, 1]).abs() / ev.sum(1)
        features = torch.stack(
            (torch.ones_like(old), 2 * old - 1, 2 * now - 1, strength), dim=1
        )
        x, y = torch.sigmoid(features @ coef.T).reshape(-1, 2, 1, 1, 1, 1, 1).unbind(1)
        on, off = post.unbind(1)
        transitioned = torch.stack(
            (on * (1 - x) + off * y, on * x + off * (1 - y)), dim=1
        )
        first, once, repeat = transitioned.unbind(3)
        shift = first * hazard
        half = shift.flip(-2) * 0.5
        flow = torch.stack(
            (first - shift, once + half, 0.6 * repeat + 0.4 * repeat.flip(-2) + half),
            dim=3,
        )
        state = flow * (1 - q) + flow.flip(-1) * q
    return loss


@torch.enable_grad()
def learn(data, prior, context):
    init = torch.tensor(INIT, dtype=DT)
    coef = init.clone()
    for _ in range(12):
        coef.requires_grad_(True)
        obj = cost(data, prior, coef) + 0.01 * ((coef - init) ** 2).sum()
        grad = torch.autograd.grad(obj, coef)[0]
        if not context:
            grad[:, 1:] = 0
        coef = (coef - grad).detach()
    return coef.numpy()


def fit(seed):
    counts, prior, traces = h.training(seed)
    packed = c.pack(traces)
    reference = c.learn(packed, prior, True)
    target = targets(traces)
    data = [(*row, y) for row, y in zip(packed, target, strict=True)]
    weights = [learn(data, prior, ctx) for ctx in (True, False)]
    for coef in weights:
        loss = 0.0
        for trace in traces:
            for (row, _), state in zip(
                trace, b.run(trace, prior, rule=c.policy(coef)), strict=True
            ):
                pred = row[3] * b.mode(state)[:, None]
                probs = pred.ravel() @ row[5] / pred.sum()
                loss -= np.log(max(probs[row[4].index(row[1].checked)], 1e-14))
        assert (
            abs(loss / len(traces) - float(cost(data, prior, torch.tensor(coef))))
            < 1e-10
        )
    return counts, prior, weights, reference


def trial(seed, k, params, kind):
    counts, prior, weights, reference = params
    release = scenario(seed, k, kind)
    logs = [paired(seed, k, params[:3], release, rev) for rev in (False, True)]
    logs.extend(
        d.live(seed, k, counts, prior, c.policy(weights[0]), name, release)
        for name in ("direct", "output", "now")
    )
    intact = True
    for (r, i, stats), (s, j, _), (t, w, _) in zip(*logs[:3], strict=True):
        assert (
            r[2] == t[2] and np.array_equal(r[7], t[7]) and i["memory"] == w["separate"]
        )
        intact = bool(intact and r[2] == s[2])
        stats["prefix"] = int(intact)
        if intact:
            assert (
                np.array_equal(r[7], s[7])
                and i["memory"] == j["context_reader"]
                and i["fixed_reader"] == j["constant"]
            )
    base = d.live(seed, k, counts, prior, c.policy(reference), "memory", release)
    logs.append([(row, {"likelihood": ids["memory"]}, {}) for row, ids, _ in base])
    return m.score(seed, k, logs)


def batch(seed, kind, trainer=fit):
    params = trainer(seed)
    return [trial(seed, k, params, kind) for k in range(8)]


def study(seeds, trainer=fit):
    kinds = [KINDS[i % 3] for i in range(len(seeds))]
    return {
        "version": a.version(),
        "kinds": kinds,
        "batches": [
            batch(seed, kind, trainer) for seed, kind in zip(seeds, kinds, strict=True)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
