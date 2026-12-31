"""Adjust the strength of a hidden transition only after observing a new reply."""

import hashlib
import json

import numpy as np
import torch
from rtm_repair_memodaydory_fernshoalwren import (
    a,
    acquire,
    agree,
    base,
    d,
    rank,
    targets,
)

SEEDS = range(344301001, 344301009)
GRID = (0, 1, -1, 4, -4, 16, -16)
KINDS = ("pair", "full", "flat")


def change(U, V):
    a1 = V * U.sum(1, keepdim=True)
    b1 = U * V.sum(1, keepdim=True)
    return (a1 - b1) / (a1 + b1).clamp_min(1.0e-100)


def modify(f, score, alpha):
    b = f - 0.42
    odds = (alpha * score).exp()
    amount = b.abs() / 0.4
    return 0.42 + b * odds / ((1 - amount) + amount * odds)


def transition(f, score, alpha, effect, **kwargs):
    return modify(f, score.flip(1) if effect == "swap" else score, alpha)


def fingerprint(items):
    h = hashlib.sha256()
    for x in items:
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def forward(data, core, kind, alpha, effect="real", op=transition, track=None):
    p, e, _, obs, masks, tabs, _, baseline, _ = data
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    prior = p.new_tensor(base.MASS)[None, :, None, None, None]
    compact = kind in ("pair", "flat")
    if compact:
        P = p.sum(2)[:, None] * prior[..., 0]
        H = base.normalize(p.transpose(-1, -2))
        if kind == "pair":
            P = P[..., None] * torch.eye(2, dtype=p.dtype)
            H = H[:, :, :, None].expand(-1, -1, -1, 2, -1)
    else:
        state = p[:, None] * prior
    out = []
    for t in range(20):
        if compact:
            product = P[..., None] * H[:, None]
            state = (product.sum(-2) if kind == "pair" else product).transpose(-1, -2)
        raw = state * obs[:, t, None]
        z = raw.sum((1, 2, 3, 4))
        assert z.min() > 0
        post = raw / z[:, None, None, None, None]
        ans = base.answers(post.sum(1), masks[:, t], tabs[:, t])
        out.append(ans)
        U = state.sum((-2, -1))
        V = post.sum((-2, -1))
        score = change(U, V)
        if t == 0:
            assert score.abs().max() < 1e-10
        now = V.sum(2)
        before = U.sum(2)
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - before).abs().sum(1),
            ],
            1,
        )
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        after = (1 - forget) * post + forget * prior * post.sum(1, keepdim=True)
        moved = 0.9 * after + 0.05 * (
            after[:, :, :, base.GROUP[1]] + after[:, :, :, base.GROUP[2]]
        )
        orig = base.switches(p, scale, lag, e[:, t + 2 : t + 5, 40].flip(-1))
        f = op(
            orig,
            score,
            alpha,
            effect,
            state=state,
            post=post,
            obs=obs[:, t],
            baseline=baseline[:, t],
            now=now,
            U=U,
            V=V,
        )
        assert f.min() >= 0.02 - 1.0e-12 and f.max() <= 0.82 + 1.0e-12
        if kind == "twin":
            # Keep one dense joint by reconstructing each previous-mode component.
            state = torch.zeros_like(moved)
            for old in range(2):
                for new in range(2):
                    edge = moved[..., old] * (f if old != new else 1 - f)[..., None]
                    u = edge.sum(-1, keepdim=True)
                    v = edge.sum(1, keepdim=True)
                    state[..., new] += u * (
                        v / v.sum(-1, keepdim=True).clamp_min(1e-100)
                    )
        elif kind == "full":
            state = (
                moved * (1 - f[..., None, None]) + moved.flip(-1) * f[..., None, None]
            )
        else:
            kernel = torch.where(
                torch.eye(2, dtype=torch.bool),
                1 - f[..., None, None],
                f[..., None, None],
            )
            w = kernel[..., None] * moved.transpose(-1, -2)[:, :, :, None]
            if kind == "flat":
                w = w.sum(-2)
            P = w.sum(-1)
            H = base.normalize(w.sum(1))
        if track is not None:
            track.append(
                [
                    fingerprint([P, H, ans] if compact else [state, ans]),
                    score.abs().flatten(1).amax(1).tolist(),
                    (f - orig).abs().flatten(1).amax(1).tolist(),
                ]
            )
    return torch.stack(out, 1)


def choose(data, core, kind, op):
    losses = []
    for alpha in GRID:
        y = forward(data, core, kind, alpha, op=op)
        losses.append((y - data[-1]).square().sum(-1).mean().item())
    return next(
        a1 for a1, b1 in zip(GRID, losses, strict=True) if b1 <= min(losses) + 1e-12
    ), losses


def restoration(data, coef, core, context, alpha, op):
    def replay(certain):
        priors = []
        for _, flips, ar in context:
            clean = [
                (x, y ^ int(bit), b) for (x, y, b), bit in zip(ar, flips, strict=True)
            ]
            priors.append(a.initial(clean if certain else ar, coef, certain))
        start = torch.from_numpy(np.stack(priors))
        if not certain:
            assert torch.equal(start, data[0])
        track = []
        pred = forward([start, *data[1:]], core, "pair", alpha, op=op, track=track)
        return pred, track

    old, trace = replay(False)
    repaired, changed = replay(True)
    for certain, expected, records in [(False, old, trace), (True, repaired, changed)]:
        again, h = replay(certain)
        assert records == h and torch.equal(again, expected)
    return old, repaired, trace, [t[0] for t in changed]


def assess(data, models, coef, context, chosen, op, extra=None):
    core = models["adjust"]
    alpha = chosen["pair"]
    mem, repaired, trace, fixed = restoration(data, coef, core, context, alpha, op)
    probs = {"memory": mem}
    for kind in KINDS:
        probs[kind + "_off"] = forward(data, core, kind, 0, op=op)
        if kind != "pair":
            probs[kind + "_same"] = forward(data, core, kind, alpha, op=op)
            probs[kind + "_fit"] = forward(data, core, kind, chosen[kind], op=op)
    probs["negative"] = forward(data, core, "pair", -alpha, op=op)
    probs["swap"] = forward(data, core, "pair", alpha, "swap", op)
    for k, (name, mode, ratio) in a.PATHS.items():
        probs["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        probs[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=mem.dtype), "memory", 1.0
        )
    errors = [
        agree(mem, forward(data, core, "twin", alpha, op=op)),
        agree(probs["full_off"], probs["adjust"]),
        agree(
            probs["pair_off"], base.forward(data, core, None, "factor_pick_recent", 0.0)
        ),
        agree(
            probs["flat_off"], base.forward(data, core, None, "factor_pick_off", 0.0)
        ),
        agree(mem[:, :1], probs["pair_off"][:, :1]),
    ]
    if extra:
        extra(probs, data, models, chosen)
    for p1 in probs.values():
        rank(p1)
    rank(repaired)
    return probs, repaired, trace, fixed, errors


def study(seeds, op=transition, extra=None, options=None):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    training, count = d.training(first + 80000, coef, n, models)
    tune = choose if options is None else options
    fit = {k: tune(training, models["adjust"], k, op) for k in KINDS}
    chosen = {k: v[0] for k, v in fit.items()}
    data, sealed, context = acquire(first, coef, models, n)
    pred, fixed, trace, hashes, err = assess(
        data, models, coef, context, chosen, op, extra
    )
    gold = targets(sealed, pred["memory"])
    return {
        "training": fit,
        "checks": count,
        "errors": err,
        "hashes": hashes,
        "trace": trace,
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "repaired": fixed.tolist(),
        "histories": [[at, any(flips)] for at, flips, _ in context],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
