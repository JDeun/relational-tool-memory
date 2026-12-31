"""Train a common partition from counterfactuals two readings ahead."""

import json

import numpy as np
import rtm_repair_memodaydory_cherrywindauk as base
import torch
from rtm_repair_memodaydory_cherrywindauk import GROUP, MASS, a, answers
from rtm_repair_memodaydory_riverfirtern import check_grad

SEEDS = range(340301001, 340301009)
PATHS = base.PATHS.copy()
PATHS["exact"] = PATHS["memory"]
PATHS.update(
    memory=("rank_rel", "factor_pick_all_rel", 0.0),
    shared_mass=("rank_mass", "factor_pick_all_mass", 0.0),
    shared_same=("rank_rel", "factor_pick_all_mass", 0.0),
    shared_exact=("adjust", "factor_pick_all_exact", 0.0),
    shared_transfer=("adjust", "factor_pick_all_transfer", 0.0),
)

FLAGS = (np.arange(8)[:, None] == np.array([0, 3, 5, 6])).astype(float)


def features(f, key):
    if key == "mass":
        return torch.cat((f.new_tensor(FLAGS).expand(*f.shape[:-1], 4), f[..., 4:]), -1)
    return f / (f.abs().amax(-2, keepdim=True) + 1e-7)


def rank(f, key, w):
    if key in ("exact", "transfer"):
        return f[..., 0 if key == "exact" else 2]
    if key == "mass":
        f = np.concatenate((np.broadcast_to(FLAGS, (*f.shape[:-1], 4)), f[..., 4:]), -1)
    else:
        f = f / (np.abs(f).max(-2, keepdims=True) + 1e-7)
    return f @ w


def choose(key, w, f, mass):
    if not key.startswith("all_"):
        return base.choose(key, w, f, mass)
    pooled = (f * np.square(mass)[..., None, None]).sum((0, 1))
    return np.full((2, 2), base.best(rank(pooled, key[4:], w)))


def decide(key, w, f, mass):
    if not key.startswith("all_"):
        return base.decide(key, w, f, mass)
    pooled = (f * mass.square()[..., None, None]).sum((1, 2))
    tag = key[4:]
    z = (
        pooled[..., 0 if tag == "exact" else 2]
        if tag in ("exact", "transfer")
        else features(pooled, tag) @ w
    )
    return base.ordered(z)[:, None, None].expand_as(mass)


class State(base.State):
    policy = staticmethod(choose)


def forward(*args, **kwargs):
    return base.forward(*args, **kwargs, policy=decide)


def predictions(data, core, t, state):
    # Only used on training trajectories. Axis 1 enumerates alternative writes.
    p, e, _, obs, masks, tabs, _, _, _ = data

    def read(s, k):
        raw = s * obs[:, k, None, None]
        z = raw.sum((2, 3, 4, 5))
        post = raw / z[..., None, None, None, None]

        def repeat(x):
            return x[:, k, None].expand(-1, s.shape[1], *x.shape[2:]).flatten(0, 1)

        y = answers(post.sum(2).flatten(0, 1), repeat(masks), repeat(tabs))
        return z, post, y.reshape(len(p), s.shape[1], 4)

    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    z, post, y = read(state, t + 1)
    assert (z - z[:, :1]).abs().max() < 1e-10 and (y - y[:, :1]).abs().max() < 1e-10
    now = post.sum((3, 4, 5))
    before = state.sum((3, 4, 5))
    info = torch.stack(
        (
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(-1),
            (now - before).abs().sum(-1),
        ),
        -1,
    )
    forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
        ..., None, None, None, None
    ]
    prior = p.new_tensor(MASS)[None, None, :, None, None, None]
    joint = (1 - forget) * post + forget * prior * post.sum(2, keepdim=True)
    moved = 0.9 * joint + 0.05 * (joint[..., GROUP[1], :] + joint[..., GROUP[2], :])
    flip = base.switches(p, scale, lag, e[:, t + 3 : t + 6, 40].flip(-1))[
        :, None, :, :, None, None
    ]
    following = (1 - flip) * moved + flip * moved.flip(-1)
    return y, read(following, t + 2)[-1]


def branches(total, Q):
    return (total[..., None, None, None] * Q).permute(0, 3, 4, 1, 5, 2)


def examples(data, core):
    rows = []

    def coach(t, f, total, Q):
        if t >= 18:
            return
        x = (f * total.square()[..., None, None]).sum((1, 2))
        y, z = predictions(data, core, t, branches(total, Q))
        rows.append((x, y, z))

    path = base.forward(data, core, None, "factor_pick_recent", 0.0, coach=coach)
    X, near, far = (torch.stack(r, 1) for r in zip(*rows, strict=True))
    assert (near[:, :, 3] - path[:, 1:19]).abs().max() < 1e-10
    assert (far[:, :, 3] - path[:, 2:]).abs().max() < 1e-10
    return X, (far - data[-1][:, 2:, None]).square().sum(-1)


@torch.enable_grad()
def fit(x, cost, key):
    # Scale by one constant, preserving the relative importance of each gap.
    regret = cost - cost.amin(-1, keepdim=True)
    regret = regret / regret.mean().clamp_min(1e-10)
    X = features(x, key)
    w = torch.zeros(5, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.1)

    def loss(u):
        return ((X @ u).softmax(-1) * regret).sum(-1).mean()

    curve = []
    for _ in range(24):
        opt.zero_grad()
        v = loss(w)
        v.backward()
        opt.step()
        curve.append(v.item())
    return w.detach().numpy().copy(), curve, check_grad(loss, w)


def train(first, coef, n=8):
    models, curves = base.train(first, coef, n)
    X, cost = examples(a.model.matched(first, coef, n), models["adjust"])
    curves["rank"] = {}
    for key in ("rel", "mass"):
        w, curve, error = fit(X, cost, key)
        models["rank_" + key] = w
        curves["rank"][key] = [curve, error]
    return models, curves


def run(*args, **kw):
    kw.setdefault("cls", State)
    kw.setdefault("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    return base.run(*args, **kw)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
