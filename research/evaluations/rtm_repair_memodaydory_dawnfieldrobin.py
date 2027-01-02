"""Route on the state before applying the public answer map."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_maplebrooktern as late
import torch
from rtm_repair_memodaydory_maplebrooktern import (
    ZERO,
    a,
    agree,
    archive,
    b,
    base,
    choose,
    collect,
    cost,
    e,
    error,
    features,
    fit,
    gate,
    init,
    masked,
    norm,
    rank,
    residual,
    split,
    state,
    targets,
)

SEEDS = range(356501001, 356501009)


class Frame(NamedTuple):
    x: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    mask: torch.Tensor
    tabs: torch.Tensor


def stream(data, core, parts, limit=20):
    pa, pb, odds = parts
    p = torch.cat([pa, pb])
    signs, obs = [torch.cat([data[k], data[k]]) for k in (1, 3)]
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    prior = p.new_tensor(base.MASS)[None, :, None, None]
    left = p.sum(2)[:, None] * prior
    right = norm(p, 2)
    alpha = odds
    tape = []
    states = []
    for t in range(limit):
        post, right, z = state.compact_step(left, right, obs[:, t])
        assert z.min() > 0
        u, v = z.chunk(2)
        alpha = alpha + (u.log() - v.log())
        q = torch.cat((alpha.sigmoid(), (-alpha).sigmoid()))
        raw = post.sum(1)[:, :, None, :] * right
        states.append(raw)
        now = post.sum((2, 3))
        prev = left.sum((2, 3))
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ],
            1,
        )
        r = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[:, None, None, None]
        after = post * (1 - r) + post.sum(1, keepdim=True) * prior * r
        f = base.switches(p, scale, lag, signs[:, t + 2 : t + 5, 40].flip(-1))
        edge = f[..., None].expand(-1, -1, -1, 2)
        moved = 0.9 * right + 0.1 * state.neighbor(right)
        left, right = state.transport(after, moved, edge)
        tape.append((left, right, q, z))
    current = torch.stack([v[2].chunk(2)[0] for v in tape], 1)
    za, zb = torch.stack([v[3] for v in tape], 1).chunk(2)
    raw = torch.stack(states, 1)
    x = features(raw.sum(3).flatten(2), odds.sigmoid(), current, za, zb)
    return Frame(x, *raw.chunk(2), data[4][:, :limit], data[5][:, :limit]), tape


def combine(z, q=None):
    if q is None:
        q = z.x[..., 10]
    v = q[..., None, None, None]
    return v * z.left + (1 - v) * z.right


def project(z, v):
    return base.answers(
        v.flatten(0, 1), z.mask.flatten(0, 1), z.tabs.flatten(0, 1)
    ).reshape(*z.x.shape[:2], 4)


def late_features(z):
    a0 = project(z, z.left)
    a1 = project(z, z.right)
    return torch.cat(
        [a0, a1, z.x[..., 8:13], 0.5 * (a0 - a1).abs().sum(-1, keepdim=True)], -1
    )


def log_scale(x, net, h, extra=None):
    bank, out = split(net)
    pre = x[..., :8] @ bank[h]
    if extra is not None:
        pre = pre + extra
    return (pre.tanh() @ out).reshape(*pre.shape[:-1], 2, 2)


def scale(mass, g):
    v = (g - g.amax((-1, -2), keepdim=True)).exp()
    return v / (v * mass).sum((-1, -2), keepdim=True)


def tilted(z, p, g):
    return project(z, p * scale(p.sum(3), g).unsqueeze(3))


def folded(z, p, g0, g1, w):
    a = p.sum(3)
    t = w[..., None, None]
    factor = t * scale(a, g0) + (1 - t) * scale(a, g1)
    return project(z, p * factor.unsqueeze(3))


def dispatch(z, net, index):
    flat = z.x.reshape(-1, 14)
    idx = index.flatten()
    dest = flat.new_empty((len(flat), 2, 2))
    counts = []
    for h in (0, 1):
        rows = (idx == h).nonzero().flatten()
        counts.append(len(rows))
        if len(rows):
            dest.index_copy_(0, rows, log_scale(flat.index_select(0, rows), net, h))
    assert sum(counts) == len(flat)
    return tilted(z, combine(z), dest.reshape(*index.shape, 2, 2)), counts


def external(z, net, w):
    x = z.x
    u = torch.einsum("bti,ij->btj", x, w[:56].reshape(14, 4)).tanh()
    idx = ((u * w[56:]).sum(-1) < -1.0e-12).long()
    bank = net[:64].reshape(2, 8, 4)[idx]
    pre = torch.einsum("bti,btij->btj", x[..., :8], bank)
    g = (
        (pre.tanh()[..., None] * net[64:].reshape(4, 4))
        .sum(-2)
        .reshape(*idx.shape, 2, 1, 2)
    )
    q = x[..., 10, None, None, None]
    v = (q * z.left + (1 - q) * z.right) * g.exp()
    v = v / v.sum((2, 3, 4), keepdim=True)
    vec = v[:, :, 0] + torch.where(z.mask[..., None], v[:, :, 1].flip(-1), v[:, :, 1])
    out = torch.einsum("bti,btij->btj", vec.flatten(2), z.tabs)
    return out, idx, [int((idx == h).sum()) for h in (0, 1)]


def correction(z, net, h, w, mode):
    extra = residual(z.x, w)
    g = log_scale(z.x, net, h, extra if mode == "adapter" else None)
    pred = tilted(z, combine(z), g)
    if mode == "output":
        pred = (pred.clamp_min(1.0e-12).log() + extra).softmax(-1)
    return pred


def train_data(seed, n, core, coef):
    data, sealed, records = collect(seed, n, coef)
    z, _ = stream(data, core, archive(records, coef))
    y = torch.eye(4, dtype=z.x.dtype)[targets(sealed, project(z, combine(z)))]
    return z, y


def train(first, n, core, coef):
    a0, y0 = train_data(first + 80000, n, core, coef)
    params = {}
    stats = {}

    def learn(k, length, fn):
        params[k], stats[k] = fit(init(length), fn)
        return params[k]

    q = a0.x[..., 10]
    raw = combine(a0)

    def train_blocks(v):
        return sum(
            (cost(tilted(a0, raw, log_scale(a0.x, v, h)), y0) * weight).mean()
            for h, weight in enumerate((q, 1 - q))
        )

    net = learn("blocks", 80, train_blocks)
    old = late_features(a0)
    oldnet = learn(
        "late_blocks",
        80,
        lambda v: 0.5 * sum(cost(late.expert(old, v, h), y0).mean() for h in (0, 1)),
    )
    z, y = train_data(first + 90000, n, core, coef)
    x = z.x
    avg = x[..., 8:13].mean((0, 1))
    blind = masked(x, avg)
    p = combine(z)
    g0, g1 = [log_scale(x, net, h) for h in (0, 1)]
    l, r = [tilted(z, p, g) for g in (g0, g1)]
    fixed = int(cost(r, y).mean() < cost(l, y).mean() - 1.0e-12)
    design = late.Design()
    learn("memory", 60, lambda w: design.loss(gate(x, w), x, y, l, r))
    learn("blind", 60, lambda w: design.loss(gate(blind, w), x, y, l, r))
    learn(
        "direct",
        60,
        lambda w: cost(project(z, combine(z, gate(x, w).sigmoid())), y).mean(),
    )
    learn(
        "both", 60, lambda w: cost(folded(z, p, g0, g1, gate(x, w).sigmoid()), y).mean()
    )
    for key in ("adapter", "output"):
        learn(key, 60, lambda w, k=key: cost(correction(z, net, fixed, w, k), y).mean())
    ab = late_features(z)
    u, v = [late.expert(ab, oldnet, h) for h in (0, 1)]
    learn("late", 60, lambda w: design.loss(gate(ab, w), ab, y, u, v))
    return params, stats, avg, fixed, [float(cost(r0, y).mean()) for r0 in (l, r)]


def folding_check(z, net, w):
    with torch.enable_grad():
        q = z.x[..., 10].clone().requires_grad_()
        tau = gate(z.x, w).sigmoid().detach().requires_grad_()
        g0, g1 = [log_scale(z.x, net, h).requires_grad_() for h in (0, 1)]
        p = combine(z, q)
        l, r = [tilted(z, p, g) for g in (g0, g1)]
        slow = tau[..., None] * l + (1 - tau[..., None]) * r
        fast = folded(z, p, g0, g1, tau)
        direct = q[..., None] * project(z, z.left) + (1 - q[..., None]) * project(
            z, z.right
        )
        plain = project(z, p)
        results = [agree(slow, fast), agree(direct, plain)]
        weight = p.new_tensor([0.2, -0.1, 0.4, 0.8])

        def grad(a):
            return torch.autograd.grad(
                (a * weight).sum(), (q, tau, g0, g1), retain_graph=True
            )

        results.extend(
            error(u, v)
            for u, v in zip(grad(fast + plain), grad(slow + direct), strict=True)
        )
        return results


def inspect_route(data, core, parts, params, errors):
    net = params["blocks"]
    w = params["memory"]
    z, tape = stream(data, core, parts)
    idx = choose(z.x, w)
    y, counts = dispatch(z, net, idx)
    ref = []
    combined, level, _ = state.simulate(
        data, core, parts, ZERO, state.Rule(), "external", track=ref
    )
    old = torch.cat(parts[:2])
    raw = []
    for t, (row, other) in enumerate(zip(tape, ref, strict=True)):
        for u, v in zip(row, (other[0], other[1], other[2], other[4]), strict=True):
            errors.append(error(u, v))
        fresh = old * torch.cat([data[3][:, t]] * 2)
        raw.append(fresh / fresh.sum((1, 2, 3), keepdim=True))
        old = other[0].sum(1)[:, :, None, :] * other[1]
    v = torch.stack(raw, 1)
    z1, z2 = torch.stack([h[4] for h in ref], 1).chunk(2)
    fx = features(v.sum(3).flatten(2), parts[2].sigmoid(), level, z1, z2)
    outward = Frame(fx, *v.chunk(2), z.mask, z.tabs)
    out, which, external_counts = external(outward, net, w)
    assert torch.equal(idx, which) and counts == external_counts
    errors.extend(
        [
            error(z.x, fx),
            error(z.left, outward.left),
            error(z.right, outward.right),
            agree(y, out),
            agree(project(z, combine(z)), combined),
        ]
    )
    checks = folding_check(z, net, params["both"])
    errors.extend(checks)
    for t in range(1, 21):
        cut = [
            v if v is None or j == 0 else v[:, : t + 4] if j == 1 else v[:, :t]
            for j, v in enumerate(data)
        ]
        local, steps = stream(cut, core, parts, t)
        indices = choose(local.x, w)
        assert torch.equal(indices, idx[:, :t])
        errors.extend(
            [
                agree(dispatch(local, net, indices)[0], y[:, :t]),
                error(local.x, z.x[:, :t]),
            ]
        )
        errors.extend(error(u, v) for u, v in zip(steps[-1], tape[t - 1], strict=True))
    return z, y, idx, out, [b.fingerprint(list(v)) for v in tape], counts, checks


def alternatives(data, core, parts, params, z, idx, avg, fixed, errors):
    x = z.x
    net = params["blocks"]
    w = params["memory"]
    muted = masked(x, avg)
    shuffle = x.clone()
    shuffle[..., 8:13] = x[..., 8:13].roll(1, 0)
    pa, _, odds = parts
    uniform = torch.full_like(pa, 1.0 / pa[0].numel())
    neutral, _ = stream(data, core, (uniform, uniform, odds * 0))
    empty = choose(neutral.x, w)
    off = choose(muted, w)
    paths = {
        "fixed": torch.full_like(idx, fixed),
        "off": off,
        "blind": choose(muted, params["blind"]),
        "negative": 1 - idx,
        "swap": choose(shuffle, w),
        "posterior": (x[..., 10] < 0.5 - 1.0e-12).long(),
        "prior": (x[..., 8] < 0.5 - 1.0e-12).long(),
        "lag": (x[..., 9] < 0.5 - 1.0e-12).long(),
        "mask_held": idx,
        "route_only": idx,
        "empty": empty,
        "empty_route": empty,
    }
    pred = {}
    for name, choice in paths.items():
        obs = neutral if name in ("empty", "route_only") else z
        pred[name] = dispatch(obs, net, choice)[0]
    for k in ("adapter", "output"):
        pred[k] = correction(z, net, fixed, params[k], k)
    prob = gate(x, params["direct"]).sigmoid()
    pred["direct"] = project(z, combine(z, prob))
    pred["weighted"] = project(z, combine(z))
    pred["clean_only"] = project(z, z.left)
    pred["doubt_only"] = project(z, z.right)
    errors.append(
        agree(
            pred["direct"],
            prob[..., None] * pred["clean_only"]
            + (1 - prob[..., None]) * pred["doubt_only"],
        )
    )
    pred["wide"] = e.simulate(data, core, "full", parts, 0)[0]
    pred["adjust"] = b.forward(data, core, "full", 0)
    p = combine(z)
    g0, g1 = [log_scale(x, net, h) for h in (0, 1)]
    pred["left"] = tilted(z, p, g0)
    pred["right"] = tilted(z, p, g1)
    for key, alpha in (
        ("both", gate(x, params["both"]).sigmoid()),
        ("expanded", x[..., 10]),
    ):
        pred[key] = folded(z, p, g0, g1, alpha)
        errors.append(
            agree(
                pred[key],
                alpha[..., None] * pred["left"]
                + (1.0 - alpha[..., None]) * pred["right"],
            )
        )
    after = late_features(z)
    pred["late"] = late.dispatch(
        after, params["late_blocks"], choose(after, params["late"])
    )[0]
    for k, ix in paths.items():
        if k not in ("empty", "route_only"):
            errors.append(
                agree(
                    pred[k],
                    torch.where(ix[..., None] == 0, pred["left"], pred["right"]),
                )
            )
    return pred, paths


@torch.no_grad()
def study(seeds):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = train(first, n, core, coef)
    data, sealed, records = collect(first, n, coef)
    parts = archive(records, coef)
    errors = []
    x, y, idx, ext, hashes, counts, check1 = inspect_route(
        data, core, parts, params, errors
    )
    pred, paths = alternatives(data, core, parts, params, x, idx, avg, fixed, errors)
    pred.update(memory=y, external=ext)
    paths["memory"] = idx
    errors.extend(
        [
            agree(y, pred["mask_held"]),
            agree(y, torch.where(idx[..., None] == 0, pred["left"], pred["right"])),
        ]
    )
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=y.dtype), "memory", 1.0
    )
    corrected = archive(records, coef, True)
    fresh, repair, choice, _, fixed_hashes, _, check2 = inspect_route(
        data, core, corrected, params, errors
    )
    paths["repair"] = choice
    pred["repair"] = repair
    pred["repair_direct"] = project(fresh, combine(fresh))
    pred["repair_held"] = dispatch(fresh, params["blocks"], idx)[0]
    pred["repair_choice"] = dispatch(x, params["blocks"], choice)[0]
    for tag, old, seen, route, signatures in (
        (False, y, x, idx, hashes),
        (True, repair, fresh, choice, fixed_hashes),
    ):
        again, tape = stream(data, core, archive(records, coef, tag))
        key = choose(again.x, params["memory"])
        assert torch.equal(key, route) and all(
            torch.equal(i, j) for i, j in zip(seen, again, strict=True)
        )
        assert torch.equal(dispatch(again, params["blocks"], key)[0], old)
        assert signatures == [b.fingerprint(list(v)) for v in tape]
    for v in pred.values():
        rank(v)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, y)
    return {
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "routes": {k: v.tolist() for k, v in paths.items()},
        "counts": counts,
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
        "errors": errors,
        "states": [hashes, fixed_hashes],
        "fit": coef.tolist(),
        "fold": [check1, check2],
        "trust": x.x[..., 10].tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "restored": fresh.x[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "mass": [z for _, _, z in records],
        "training": journal,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
