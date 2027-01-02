"""Choose a single nonlinear block before evaluating it, under matched access."""

import json

import rtm_repair_memodaydory_frostmarshdove as state
import torch
from rtm_repair_memodaydory_fircrestauk import (
    ZERO,
    a,
    agree,
    archive,
    b,
    base,
    collect,
    e,
    error,
    norm,
    rank,
    targets,
)

SEEDS = range(356101001, 356101009)


def features(raw, initial, q, za, zb):
    p0, p1 = raw.chunk(2)
    before = torch.cat([initial[:, None], q[:, :-1]], 1)
    old = initial[:, None].expand_as(q)
    dist = (p0 - p1).abs().sum(-1) * 0.5
    return torch.cat([p0, p1, torch.stack((old, before, q, za, zb, dist), -1)], -1)


def stream(data, core, parts, limit=20):
    pa, pb, odds = parts
    p = torch.cat([pa, pb])
    signs, obs, masks, tabs = [torch.cat([data[k], data[k]]) for k in (1, 3, 4, 5)]
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    prior = p.new_tensor(base.MASS)[None, :, None, None]
    left = p.sum(2)[:, None] * prior
    right = norm(p, 2)
    alpha = odds
    tape = []
    answers = []
    for t in range(limit):
        post, right, z = state.compact_step(left, right, obs[:, t])
        assert z.min() > 0
        u, v = z.chunk(2)
        alpha = alpha + (u.log() - v.log())
        q = torch.cat((alpha.sigmoid(), (-alpha).sigmoid()))
        raw = post.sum(1)[:, :, None, :] * right
        answers.append(base.answers(raw, masks[:, t], tabs[:, t]))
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
    x = features(torch.stack(answers, 1), odds.sigmoid(), current, za, zb)
    return x, tape


def mix(x, q):
    return q[..., None] * x[..., :4] + (1 - q[..., None]) * x[..., 4:8]


def split(w):
    return w[:64].reshape(2, 8, 4), w[64:].reshape(4, 4)


def expert(x, net, h, extra=None, where=None):
    panels, out = split(net)
    pre = x[..., :8] @ panels[h]
    if where == "adapter":
        pre = pre + extra
    skip = x[..., h * 4 : h * 4 + 4].clamp_min(1.0e-12).log()
    logits = skip + pre.tanh() @ out
    if where == "output":
        logits = logits + extra
    return logits.softmax(-1)


def gate(x, w):
    return (x @ w[:56].reshape(14, 4)).tanh() @ w[56:]


def residual(x, w):
    inputs = torch.cat(
        (x, (x[..., 10:11] - x[..., 8:9]), x[..., 13:14] * (x[..., 10:11] - 0.5)), -1
    )
    return (inputs @ w[:48].reshape(16, 3)).tanh() @ w[48:].reshape(3, 4)


def choose(x, w):
    return (gate(x, w) < -1.0e-12).long()


def dispatch(x, net, index):
    # Group rows before evaluating either nonlinear block.
    flat = x.reshape(-1, 14)
    ids = index.reshape(-1)
    assert ids.numel() == flat.shape[0]
    result = flat.new_empty((len(ids), 4))
    hits = []
    for h in (0, 1):
        rows = (ids == h).nonzero().flatten()
        hits.append(len(rows))
        if len(rows):
            result.index_copy_(0, rows, expert(flat.index_select(0, rows), net, h))
    assert sum(hits) == len(ids)
    return result.reshape(*index.shape, 4), hits


def external(x, net, w):
    # Independent gather, one selected matrix per row. No precomputed block outputs.
    g = torch.einsum("bti,ij->btj", x, w[:56].reshape(14, 4)).tanh()
    idx = ((g * w[56:]).sum(-1) < -1.0e-12).long()
    k = net[:64].reshape(2, 8, 4)[idx]
    pre = torch.einsum("bti,btij->btj", x[..., :8], k)
    corr = (pre.tanh()[..., None] * net[64:].reshape(4, 4)).sum(-2)
    ref = torch.where(idx[..., None] == 0, x[..., :4], x[..., 4:8])
    v = ref.clamp_min(1.0e-12) * corr.exp()
    return v / v.sum(-1, keepdim=True), idx, [int((idx == h).sum()) for h in (0, 1)]


def masked(x, avg):
    base = x.clone()
    base[..., 8:13] = avg
    return base


def init(n):
    return 0.18 * torch.sin(torch.arange(1, n + 1, dtype=torch.float64) * 1.71)


def cost(p, y):
    return (p - y).square().sum(-1)


def fit(start, loss):
    with torch.enable_grad():
        w = start.clone().requires_grad_()
        opt = torch.optim.Adam([w], lr=0.03)
        curve = []

        def obj(w):
            return loss(w) + 1.0e-4 * w.square().sum()

        for step in range(24):
            opt.zero_grad()
            val = obj(w)
            curve.append(val.item())
            val.backward()
            assert torch.isfinite(w.grad).all()
            if step == 0:
                with torch.no_grad():
                    d = torch.cos(torch.arange(len(w), dtype=w.dtype))
                    d = d / d.norm()
                    grad = (w.grad @ d).item()
                    fd = ((obj(w + 1.0e-5 * d) - obj(w - 1.0e-5 * d)) / 2.0e-5).item()
                    assert abs(grad - fd) < 1.0e-6
            opt.step()
    return w.detach(), (curve, grad, fd)


def train_data(seed, n, core, coef):
    data, sealed, records = collect(seed, n, coef)
    x, _ = stream(data, core, archive(records, coef))
    y = torch.eye(4, dtype=x.dtype)[targets(sealed, mix(x, x[..., 10]))]
    return x, y


class Design:
    def target(self, x, y, l, r):
        return cost(r, y) - cost(l, y)

    def loss(self, score, x, y, l, r):
        return (score - self.target(x, y, l, r)).square().mean()


def train(first, n, core, coef, design):
    a0, y0 = train_data(first + 80000, n, core, coef)
    params = {}
    stats = {}

    def learn(k, length, fn):
        params[k], stats[k] = fit(init(length), fn)
        return params[k]

    net = learn(
        "blocks",
        80,
        lambda v: 0.5 * sum(cost(expert(a0, v, h), y0).mean() for h in (0, 1)),
    )
    x, y = train_data(first + 90000, n, core, coef)
    avg = x[..., 8:13].mean((0, 1))
    blind = masked(x, avg)
    l, r = expert(x, net, 0), expert(x, net, 1)
    fixed = int(cost(r, y).mean() < cost(l, y).mean() - 1.0e-12)
    learn("memory", 60, lambda w: design.loss(gate(x, w), x, y, l, r))
    learn("blind", 60, lambda w: design.loss(gate(blind, w), x, y, l, r))
    learn("direct", 60, lambda w: cost(mix(x, gate(x, w).sigmoid()), y).mean())
    learn(
        "both",
        60,
        lambda w: cost(mix(torch.cat((l, r), -1), gate(x, w).sigmoid()), y).mean(),
    )
    for kind in ("adapter", "output"):
        learn(
            kind,
            60,
            lambda w, k=kind: cost(expert(x, net, fixed, residual(x, w), k), y).mean(),
        )
    return params, stats, avg, fixed, [float(cost(z, y).mean()) for z in (l, r)]


def inspect_route(data, core, parts, params, errors):
    net = params["blocks"]
    w = params["memory"]
    x, tape = stream(data, core, parts)
    idx = choose(x, w)
    y, counts = dispatch(x, net, idx)
    ref = []
    combined, level, _ = state.simulate(
        data, core, parts, ZERO, state.Rule(), "external", track=ref
    )
    for row, other in zip(tape, ref, strict=True):
        for u, v in zip(row, (other[0], other[1], other[2], other[4]), strict=True):
            errors.append(error(u, v))
    simple, q, ans = e.simulate(data, core, "flat", parts, 0)[:3]
    z1, z2 = torch.stack([v[4] for v in ref], 1).chunk(2)
    ref_x = features(ans, parts[2].sigmoid(), level, z1, z2)
    out, which, external_counts = external(ref_x, net, w)
    assert torch.equal(idx, which) and counts == external_counts
    errors.extend(
        [
            error(x, ref_x),
            agree(simple, combined),
            error(q, level),
            agree(y, out),
            agree(mix(x, x[..., 10]), simple),
        ]
    )
    for t in range(1, 21):
        cut = [
            v if v is None or j == 0 else v[:, : t + 4] if j == 1 else v[:, :t]
            for j, v in enumerate(data)
        ]
        local, steps = stream(cut, core, parts, t)
        indices = choose(local, w)
        assert torch.equal(indices, idx[:, :t])
        errors.extend(
            [agree(dispatch(local, net, indices)[0], y[:, :t]), error(local, x[:, :t])]
        )
        errors.extend(error(u, v) for u, v in zip(steps[-1], tape[t - 1], strict=True))
    return x, y, idx, out, [b.fingerprint(list(v)) for v in tape], counts


def alternatives(data, core, parts, params, x, idx, avg, fixed, errors):
    net = params["blocks"]
    w = params["memory"]
    muted = masked(x, avg)
    shuffle = x.clone()
    shuffle[..., 8:13] = x[..., 8:13].roll(1, 0)
    pa, _, odds = parts
    uniform = torch.full_like(pa, 1.0 / pa[0].numel())
    neutral, _ = stream(data, core, (uniform, uniform, odds * 0))
    empty = choose(neutral, w)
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
        obs = (
            neutral
            if name in ("empty", "route_only")
            else muted
            if name == "mask_held"
            else x
        )
        pred[name] = dispatch(obs, net, choice)[0]
    pred["adapter"] = expert(x, net, fixed, residual(x, params["adapter"]), "adapter")
    pred["output"] = expert(x, net, fixed, residual(x, params["output"]), "output")
    pred["direct"] = mix(x, gate(x, params["direct"]).sigmoid())
    pred["weighted"] = mix(x, x[..., 10])
    pred["clean_only"] = x[..., :4]
    pred["doubt_only"] = x[..., 4:8]
    pred["wide"] = e.simulate(data, core, "full", parts, 0)[0]
    pred["adjust"] = b.forward(data, core, "full", 0)
    pred["left"] = expert(x, net, 0)
    pred["right"] = expert(x, net, 1)
    panels = torch.cat([pred["left"], pred["right"]], -1)
    pred["both"] = mix(panels, gate(x, params["both"]).sigmoid())
    pred["expanded"] = mix(panels, x[..., 10])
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
def study(seeds, design=None):
    if design is None:
        design = Design()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = train(first, n, core, coef, design)
    data, sealed, records = collect(first, n, coef)
    parts = archive(records, coef)
    errors = []
    x, y, idx, ext, hashes, counts = inspect_route(data, core, parts, params, errors)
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
    fresh, repair, choice, _, fixed_hashes, _ = inspect_route(
        data, core, corrected, params, errors
    )
    paths["repair"] = choice
    pred["repair"] = repair
    pred["repair_direct"] = mix(fresh, fresh[..., 10])
    pred["repair_held"] = dispatch(fresh, params["blocks"], idx)[0]
    pred["repair_choice"] = dispatch(x, params["blocks"], choice)[0]
    for tag, old, seen, route, signatures in (
        (False, y, x, idx, hashes),
        (True, repair, fresh, choice, fixed_hashes),
    ):
        again, tape = stream(data, core, archive(records, coef, tag))
        key = choose(again, params["memory"])
        assert torch.equal(key, route) and torch.equal(seen, again)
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
        "trust": x[..., 10].tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "restored": fresh[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "mass": [z for _, _, z in records],
        "training": journal,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
