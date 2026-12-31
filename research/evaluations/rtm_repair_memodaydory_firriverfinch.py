"""Feed posterior archive credibility into both causal mode transitions."""

import json

import rtm_repair_memodaydory_clearhazelgull as prior
import torch
from rtm_repair_memodaydory_clearhazelgull import (
    a,
    acquire,
    agree,
    b,
    base,
    rank,
    targets,
)

SEEDS = range(344901001, 344901009)


def mix(y, w):
    yes, no = y.chunk(2)
    return w[..., None] * yes + (1 - w[..., None]) * no


def simulate(data, core, kind, parts, gamma, ablate=-1):
    yes, no, start = parts
    inputs = [
        torch.cat([yes, no]),
        *(None if x is None else torch.cat([x, x]) for x in data[1:]),
    ]
    logits = start
    series = []
    evidence = []
    history = []

    def update(f, score, alpha, effect, state, obs, **kwargs):
        nonlocal logits
        u, v = (state * obs[:, None]).sum((1, 2, 3, 4)).log().chunk(2)
        logits = logits + (u - v)
        wt = logits.sigmoid()
        signal = wt - start.sigmoid()
        delta = torch.cat((signal, -signal))[:, None, None]
        shift = 0 if len(series) == ablate else alpha
        series.append(wt)
        evidence.append(u - v)
        return b.modify(f, delta, shift)

    answers = b.forward(inputs, core, kind, gamma, op=update, track=history)
    trust = torch.stack(series, 1)
    return (
        mix(answers, trust),
        trust,
        answers,
        torch.stack(evidence, 1),
        [h[0] for h in history],
    )


def dense(data, core, parts, gamma):
    # Check the two compact readers by a separate dense update and a probability recursion.
    pa, pb, odds = parts
    p = torch.cat([pa, pb])
    x1, x2 = odds.sigmoid(), (-odds).sigmoid()
    e, obs, mask, tabs = [torch.cat([data[j], data[j]]) for j in (1, 3, 4, 5)]
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    mass = p.new_tensor(base.MASS)[None, :, None, None, None]
    x = mass * p[:, None]
    probs = []
    weights = []
    for t in range(20):
        y = x * obs[:, t, None]
        z = y.sum((1, 2, 3, 4))
        r, s = z.chunk(2)
        denom = x1 * r + x2 * s
        x1, x2 = x1 * r / denom, x2 * s / denom
        weights.append(x1)
        post = y / z[:, None, None, None, None]
        probs.append(base.answers(post.sum(1), mask[:, t], tabs[:, t]))
        now = post.sum((2, 3, 4))
        prev = x.sum((2, 3, 4))
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ],
            1,
        )
        rate = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        u = post * (1 - rate) + post.sum(1, keepdim=True) * mass * rate
        v = 0.9 * u + 0.05 * (u[:, :, :, base.GROUP[1]] + u[:, :, :, base.GROUP[2]])
        f = base.switches(p, scale, lag, e[:, t + 2 : t + 5, 40].flip(-1))
        c = f - 0.42
        signal = torch.cat((x1 - odds.sigmoid(), x2 - (-odds).sigmoid()))
        factor = (-gamma * signal[:, None, None]).exp()
        f = (0.42 + c / ((1 - c.abs() / 0.4) * factor + c.abs() / 0.4))[..., None, None]
        w = (1 - f) * v + f * v.flip(-1)
        right = w.sum(1, keepdim=True)
        x = w.sum(3, keepdim=True) * (
            right / right.sum(3, keepdim=True).clamp_min(1e-100)
        )
    ans = torch.stack(probs, 1)
    weights = torch.stack(weights, 1)
    return mix(ans, weights), weights, ans


def train(first, coef, models, n):
    data, sealed, ctx = acquire(first, coef, models, n)
    parts = prior.split([ar for _, _, ar in ctx], coef)
    outputs = {
        k: torch.stack(
            [simulate(data, models["adjust"], k, parts, g)[0] for g in b.GRID]
        )
        for k in b.KINDS
    }
    truth = targets(sealed, outputs["flat"][0])
    gold = torch.eye(4, dtype=data[0].dtype)[truth]
    fitted = {}
    for k, p in outputs.items():
        scores = (p - gold).square().sum(-1).mean((1, 2)).tolist()
        fitted[k] = (
            next(
                g
                for g, l in zip(b.GRID, scores, strict=True)
                if l <= min(scores) + 1.0e-12
            ),
            scores,
        )
    return fitted, sum(t >= 0 for t, _, _ in ctx)


def study(seeds):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    data, sealed, ctx = acquire(first, coef, models, n)

    def replay(corrected):
        archives = []
        for _, flips, ar in ctx:
            if corrected:
                ar = [
                    (q, y ^ int(bit), c)
                    for (q, y, c), bit in zip(ar, flips, strict=True)
                ]
            archives.append(ar)
        priors = prior.split(archives, coef)
        result = simulate(data, core, "flat", priors, gamma)
        certain = b.forward([priors[0], *data[1:]], core, "flat", 0)
        return priors, result, certain, b.fingerprint([*result[:4], certain])

    old = replay(False)
    new = replay(True)
    for tag, reference in ((False, old), (True, new)):
        repeated = replay(tag)
        assert reference[-1] == repeated[-1] and reference[1][-1] == repeated[1][-1]
        assert torch.equal(reference[1][0], repeated[1][0])
    parts = old[0]
    y, w, components, logratio, _ = old[1]
    off, w0, comp0, _, _ = simulate(data, core, "flat", parts, 0)
    y2, w2, comp2 = dense(data, core, parts, gamma)
    pp = prior.branches(data, core, "flat", parts)
    ref, rw = prior.predict(pp, 1)
    errors = [
        agree(y, y2),
        agree(components, comp2),
        (w - w2).abs().max().item(),
        agree(y[:, :1], off[:, :1]),
        agree(off, ref),
        agree(comp0, torch.cat(pp[:2])),
        (rw - w0).abs().max().item(),
    ]
    pred = {
        "memory": y,
        "feedback_off": off,
        "trust_only": old[2],
        "repair_only": new[1][0],
        "fixed": new[2],
        "transition_only": mix(components, w0),
        "read_only": mix(comp0, w),
    }
    for key, g in (("negative", -gamma), ("plus", 4), ("minus", -4)):
        pred[key] = simulate(data, core, "flat", parts, g)[0]
    probes = []
    for j in range(20):
        erased = simulate(data, core, "flat", parts, gamma, j)[0]
        errors.append(agree(y[:, : j + 1], erased[:, : j + 1]))
        if j < 19:
            probes.append(
                [
                    (y[:, j + 1] - erased[:, j + 1]).abs().amax(1).tolist(),
                    rank(erased[:, j + 1]).tolist(),
                ]
            )
    for kind in b.KINDS:
        pred[kind + "_off"] = b.forward(data, core, kind, 0)
        if kind == "flat":
            continue
        pred[kind + "_same"] = simulate(data, core, kind, parts, gamma)[0]
        pred[kind + "_fit"] = simulate(data, core, kind, parts, fits[kind][0])[0]
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        pred[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=y.dtype), "memory", 1.0
        )
    errors.append(agree(pred["full_off"], pred["adjust"]))
    assert max(errors) < 1.0e-10
    for val in pred.values():
        rank(val)
    gold = targets(sealed, y)
    return {
        "training": fits,
        "checks": count,
        "errors": errors,
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "gold": gold.tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "trust": w.tolist(),
        "evidence": logratio.tolist(),
        "restored": [old[-1], new[-1], old[1][-1], new[1][-1]],
        "probes": probes,
        "histories": [[at, any(flips)] for at, flips, _ in ctx],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
