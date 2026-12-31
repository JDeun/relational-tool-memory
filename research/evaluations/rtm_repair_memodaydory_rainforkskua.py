"""Optimize expected joint two-step loss over all four retained partitions."""

import json
from itertools import product

import rtm_repair_memodaydory_blueshoreibis as local
import torch
from rtm_repair_memodaydory_blueshoreibis import State, a, base, forward, shared
from rtm_repair_memodaydory_riverfirtern import check_grad

SEEDS = range(340901001, 340901009)
PATHS = local.PATHS.copy()
PATHS["point"] = PATHS["memory"]
PATHS.update(
    memory=("cycle_rel", "factor_pick_local_rel", 0.0),
    global_mass=("cycle_mass", "factor_pick_local_mass", 0.0),
    global_same=("cycle_rel", "factor_pick_local_mass", 0.0),
    global_pool=("cycle_rel", "factor_pick_all_rel", 0.0),
)

# The ordering is also used by the four contractions in expected().
ACTIONS = torch.tensor(list(product(range(8), repeat=4)), dtype=torch.long)


def combine(parts):
    x = parts.flatten(1, 2)
    return sum(x[:, j].index_select(1, ACTIONS[:, j]) for j in range(4))


def forecast(data, core, t, total, Q):
    # The next likelihood depends only on the preserved wiring marginal.
    p, e, _, obs, masks, tabs, _, _, _ = data
    n = len(p)
    prior = p.new_tensor(base.MASS)
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    weighted = Q * total[..., None, None, None]
    start = weighted.sum(-1)
    assert (start - start[:, :, :, :1]).abs().max() < 1e-10
    old = start[:, :, :, 3].sum((1, 2))
    raw = weighted * obs[:, t + 1].transpose(-1, -2)[:, :, :, None, None, :]
    z = raw.sum((1, 2, 4, 5))
    assert (z - z[:, :1]).abs().max() < 1e-10
    post = raw / z[:, 0, None, None, None, None, None]
    now = combine(post.sum(-1))
    info = torch.stack(
        (
            torch.ones_like(now[..., 0]),
            (2 * z[:, :1] - 1).expand(-1, len(ACTIONS)),
            now.square().sum(-1),
            (now - old[:, None]).abs().sum(-1),
        ),
        -1,
    )
    f = fade * (info @ p.new_tensor(core[3:])).sigmoid()
    flip = base.switches(p, scale, lag, e[:, t + 3 : t + 6, 40].flip(-1))
    trans = torch.where(
        torch.eye(2, dtype=torch.bool), 1 - flip[..., None, None], flip[..., None, None]
    )

    def endpoints(joint):
        # Keep unnormalized class contributions and total evidence separately.
        moved = 0.9 * joint + 0.05 * (
            joint[..., base.GROUP[1]] + joint[..., base.GROUP[2]]
        )
        after = torch.einsum("brckig,birdc->brckgd", moved, trans)
        contribution = after * obs[:, t + 2, :, None, None]
        split = (
            contribution[..., None, :, :]
            * torch.eye(2, dtype=p.dtype)[None, :, None, None, :, None, None]
        )

        def repeat(x):
            return x[:, t + 2].repeat_interleave(32, 0)

        result = base.answers(split.flatten(0, 3), repeat(masks), repeat(tabs)).reshape(
            n, 2, 2, 8, 4
        )
        parts = torch.cat((result, contribution.sum((-1, -2))[..., None]), -1)
        return combine(parts)

    carried = endpoints(post)
    reset = endpoints(
        post.sum(-2, keepdim=True) * prior[None, None, None, None, :, None]
    )
    mixed = carried + (reset - carried) * f[..., None]
    assert mixed[..., 4].min() > 0
    y = mixed[..., :4] / mixed[..., 4:]
    assert (y.sum(-1) - 1).abs().max() < 1e-10
    return y


def direct(data, core, t, total, Q, indices):
    common = shared.branches(total, Q)
    # Directly construct complete joints for selected combinations for verification.
    blocks = torch.stack(
        [
            common[:, :, :, r, :, c].index_select(1, idx)
            for (r, c), idx in zip(
                product(range(2), repeat=2), ACTIONS[indices].T, strict=True
            )
        ],
        -1,
    )
    state = blocks.unflatten(-1, (2, 2)).transpose(3, 4)
    return shared.predictions(data, core, t, state)[1]


def examples(data, core):
    rows = []
    diag = torch.arange(8) * 585
    mixed = torch.tensor([83, 371, 1034, 2719, 3393, 3972])
    indices = torch.cat((diag, mixed))

    def coach(t, f, total, Q):
        if t >= 18:
            return
        y = forecast(data, core, t, total, Q)
        ref = direct(data, core, t, total, Q, indices)
        err = (y[:, indices] - ref).abs().max().item()
        assert err < 1e-10
        cost = (y - data[-1][:, t + 2, None]).square().sum(-1)
        rows.append(
            (f * total.square()[..., None, None], cost, y[:, 3 * 585].clone(), err)
        )

    path = base.forward(data, core, None, "factor_pick_recent", 0.0, coach=coach)
    X, cost, anchor, errors = zip(*rows, strict=True)
    assert (torch.stack(anchor, 1) - path[:, 2:]).abs().max() < 1e-10
    return torch.stack(X, 1), torch.stack(cost, 1), max(errors)


def expected(cost, prob):
    x = cost.reshape(-1, 4096)
    p = prob.reshape(-1, 4, 8)
    for j in reversed(range(4)):
        x = torch.bmm(x.reshape(len(p), -1, 8), p[:, j, :, None])
    return x.mean()


@torch.enable_grad()
def fit(x, cost, key):
    gaps = cost - cost.amin(-1, keepdim=True)
    regret = gaps / gaps.mean().clamp_min(1e-10)
    X = shared.features(x, key)
    w = torch.zeros(5, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.1)

    def loss(u):
        return expected(regret, (X @ u).softmax(-1))

    curve = []
    for _ in range(24):
        opt.zero_grad()
        v = loss(w)
        v.backward()
        opt.step()
        curve.append(v.item())
    return w.detach().numpy().copy(), curve, check_grad(loss, w)


def train(first, coef, n=8):
    models, curves = local.train(first, coef, n)
    X, cost, error = examples(a.model.matched(first, coef, n), models["adjust"])
    curves["joint_error"] = error
    curves["cycle"] = {}
    for key in ("rel", "mass"):
        w, curve, err = fit(X, cost, key)
        models["cycle_" + key] = w
        curves["cycle"][key] = [curve, err]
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
