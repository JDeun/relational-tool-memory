"""A trained overwrite cell vs a frozen contextual reader with an adapter."""

import json

import rtm_repair_memodaydory_greyhen as r
import rtm_repair_memodaydory_yellowshank as y
import torch
import torch.nn.functional as F

D = r.D
SEEDS = range(39301001, 39301004)


def reports(g, axis, n, product):
    x, q, labels = r.streams(g, axis, n, 0.45)
    if product:
        s = (x[:, :3, 1] > 0).long()
        mask = (2 * r.coins(g, n, 3) - 1).to(D)[:, :, None]
        x[:, :3, 2:] = mask * (
            labels[:, :, None] * axis[s, 0] + axis[s, 1]
        ) + 0.45 * r.rand(g, n, 3, 6)
    return x, q, labels


def project(w, z, s):
    a, b, c = (w[s] * z[:, None, :]).sum(-1).unbind(1)
    return a + b * c


def scan(w, x):
    state = x.new_zeros(len(x), 2)
    for j in range(3):
        s = (x[:, j, 1] > 0).long()
        val = project(w, x[:, j, 2:], s)
        state = state.scatter(1, s[:, None], val[:, None])
    return state


def last(x):
    return torch.stack([r.selected(x, torch.full((len(x),), i)) for i in (0, 1)], 1)


def closed(w, u):
    a, b, c = (w[None, :, :, :] * u[:, :, None, :]).sum(-1).unbind(2)
    return a + b * c


def expand(b):
    i, j = torch.triu_indices(6, 6)
    return torch.cat((b, b[..., i] * b[..., j], torch.ones_like(b[..., :1])), dim=-1)


def fitpoly(x, q, target):
    a = expand(r.selected(x, q))
    return torch.stack(
        [
            torch.linalg.solve(
                v.T @ v + torch.eye(v.shape[1], dtype=D), v.T @ target[q == k]
            )
            for k in (0, 1)
            for v in [a[q == k]]
        ]
    )


def pretrain(g, axis, net, head, product):
    x, q, labels = reports(g, axis, 2048, product)
    target = r.label(x, q, labels)
    w = r.rand(g, 2, 3, 6) * 0.15
    body = [
        v
        for k, v in net.w.items()
        if k.startswith(("model.layers.0.", "model.layers.1."))
    ] + [head]
    for v in [*body, w]:
        v.requires_grad_(True)
    params = (body, [w])
    opts = [torch.optim.Adam(v, lr=0.025) for v in params]
    for _ in range(128):
        i = torch.randint(len(x), (64,), generator=g)
        scores = [r.scores(net, head, x[i]), scan(w, x[i]).gather(1, q[i, None])[:, 0]]
        for opt, values, score in zip(opts, params, scores, strict=True):
            opt.zero_grad(set_to_none=True)
            F.softplus(-score * target[i]).mean().backward()
            torch.nn.utils.clip_grad_norm_(values, 2.0)
            opt.step()
    for opt in opts:
        opt.zero_grad(set_to_none=True)
    for v in [*body, w]:
        v.requires_grad_(False)
    return (w, r.ridge(x, q, target), fitpoly(x, q, target)), [
        sum(t.numel() for t in a) for a in params
    ]


def observe(g, axis, true, n, product):
    e = torch.randint(8, (n,), generator=g)
    s = r.coins(g, n)
    h = s ^ (y.random(g, n) >= true[e]).long()
    x, _, labels = reports(g, axis, 2 * n, product)
    x[:, -1] = r.question(h.repeat_interleave(2))
    return {
        "e": e,
        "s": s,
        "h": h,
        "x": x,
        "y": r.label(x, s.repeat_interleave(2), labels),
    }


def attach(net, head, model, obs):
    w, linear, poly = model
    y.read(net, head, linear, obs)
    u = last(obs["x"])
    obs["native"] = scan(w, obs["x"])
    obs["exact"] = closed(w, u)
    obs["poly"] = (poly * expand(u)).sum(-1)
    torch.testing.assert_close(obs["native"], obs["exact"], rtol=0, atol=1e-12)


def plain(g, axis, net, head, model, product):
    x, q, labels = reports(g, axis, 512, product)
    obs = {"x": x}
    attach(net, head, model, obs)
    target = r.label(x, q, labels) > 0
    return {
        k: int(((obs[k][torch.arange(len(x)), q] > 0) == target).sum())
        for k in ("native", "out", "direct", "poly", "exact")
    }


def experiment(seed, product):
    g, axis, net, head = r.init(seed)
    model, counts = pretrain(g, axis, net, head, product)
    true, log = y.history(g)
    cal, val = [observe(g, axis, true, n, product) for n in (256, 64)]
    for obs in (cal, val):
        attach(net, head, model, obs)
    (_, rank, hard, params), _ = y.choose(g, net, head, cal, val, log)
    temps = {
        k: y.temperature(cal, y.posterior(cal, log), k)
        for k in ("out", "direct", "poly", "native")
    }
    test = observe(g, axis, true, 512, product)
    attach(net, head, model, test)
    p = y.posterior(test, log)
    maps = {k: y.mix((test[k] * t).sigmoid(), p) - 0.5 for k, t in temps.items()}
    maps["exact"] = y.mix((test["exact"] * temps["native"]).sigmoid(), p) - 0.5
    maps["memory"] = maps.pop("native")
    maps["adapter"] = y.inner(net, head, y.inside(test, p, params, hard))
    a = (test["native"] * temps["native"]).sigmoid()
    maps.update(
        ignore=a.mean(1) - 0.5,
        reverse=y.mix(a, 1 - p) - 0.5,
        single=y.mix(a, (p > 0.5).to(D)) - 0.5,
    )
    arms, passed = y.summarize(test, maps)
    return {
        "seed": seed,
        "params": counts,
        "rank": rank,
        "hard": hard,
        "temps": temps,
        "arms": arms,
        "passed": passed,
        "plain": plain(g, axis, net, head, model, product),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return {
        name: [experiment(s + 100 * int(product), product) for s in seeds]
        for name, product in (("linear", False), ("product", True))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
