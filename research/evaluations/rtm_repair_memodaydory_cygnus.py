"""CYGNUS. Train directional moment residuals and judge their value on other tools."""

import json

import rtm_repair_memodaydory_lunette as l
import torch
from rtm_repair_memodaydory_lunette import az, c, g, k, y

FOLDS = range(15)
SEEDS = range(1, 4)
REQUESTS = ("F", "joint")
ARMS = (*y.KEYS, "plain.matrix", "plain.nonlinear")
PRIMARY = "matrix"


def seed_for(env, initial):
    return 1631000 + 10 * env + initial


def sources(env):
    return y.GRID[torch.arange(len(y.GRID)) // 3 != env]


def split(env, seed, calibration):
    gen = torch.Generator().manual_seed(seed * 100 + (21 if calibration else 11))
    pool = sources(env)
    grid = pool[
        torch.randint(len(pool), (2048 if calibration else 512,), generator=gen)
    ]
    history = k.counts(y.log(grid, 8, gen))
    target = y.empirical(k.counts(y.log(grid, 64 if calibration else 256, gen)))
    return history, target


def reflect(freq):
    return freq.view(-1, 2, 3).flip(2).flatten(1)


def signs(direction):
    one = torch.ones_like(direction)
    return torch.stack((direction, one, direction, one), 1)


def orient(freq, symmetric=True):
    if not symmetric:
        return freq, torch.ones_like(freq[:, :4])
    outer = freq[:, 0] - freq[:, 2]
    inner = freq[:, 3] - freq[:, 5]
    direction = torch.sign(torch.where(outer.abs() >= inner.abs(), outer, inner))
    return torch.where((direction < 0)[:, None], reflect(freq), freq), signs(direction)


def symridge(freq, labels, six):
    """Half weight for each view of the same observation."""
    both = torch.cat((freq, reflect(freq)))
    x = both / 8 if six else y.empirical(both)
    target = torch.cat((labels, labels * labels.new_tensor([-1, 1, -1, 1])))
    u = x - x.mean(0)
    w = torch.linalg.solve(
        u.T @ u + 0.25 * torch.eye(u.size(1), dtype=g.DT),
        u.T @ (target - target.mean(0)),
    )
    return torch.cat((w, (target.mean(0) - x.mean(0) @ w)[None]))


def baselines(freq, labels):
    return {
        "four": symridge(freq, labels, False),
        "six": symridge(freq, labels, True),
        "plain": y.ridge(freq / 8, labels),
    }


def canonical(freq, base, symmetric):
    z, sign = orient(freq, symmetric)
    prediction = y.apply(z / 8, base["six" if symmetric else "plain"])
    return z, sign, prediction


def inputs(net, freq):
    x, cal = k.features(freq)
    return net, g.memory(net, x), cal, freq


def unpack(arm):
    return not arm.startswith("plain."), arm.split(".")[-1]


def difference(base, full, truth, kind):
    pay = c.scores(truth, kind)

    def score(x):
        return c.expected(c.policy(x, kind), pay)[:, -1]

    return score(full) - score(base)


def prior_features(freq, base, kind):
    """No residual read, labels or environment at this decision point."""
    moments = y.empirical(freq)
    same = freq[:, 3:].sum(1, keepdim=True) / 8
    gap = l.margin(base, kind)[:, None]
    features = torch.cat((moments, same, base, 32 * gap), 1)
    return torch.cat((features, features.square(), base.abs(), moments.abs()), 1)


def after_features(prior, base, full, kind):
    own = difference(base, full, full, kind)
    lost = -difference(base, full, base, kind)
    changed = c.policy(base, kind)[1] != c.policy(full, kind)[1]
    return torch.cat(
        (
            prior,
            full,
            full - base,
            (full - base).abs(),
            32 * own[:, None],
            32 * lost[:, None],
            changed.double()[:, None],
        ),
        1,
    )


def regress(x, delta):
    return y.ridge(x, delta[:, None]).flatten()


def accept(x, w):
    return y.apply(x, w) > 1e-12


def fit_gate(freq, base, full, target, kind):
    before = prior_features(freq, base, kind)
    after = after_features(before, base, full, kind)
    labels = difference(base, full, target, kind)
    return {
        "before": regress(before, labels).tolist(),
        "after": regress(after, labels).tolist(),
        "interval": l.calibrate(base, full, kind, target)["gate"],
    }


def train(env, initial):
    seed = seed_for(env, initial)
    net = g.network(seed)
    freq, labels = split(env, seed, False)
    params = baselines(freq, labels)
    calibration, target = split(env, seed, True)
    models = {}
    for symmetric in (True, False):
        z, sign, base = canonical(freq, params, symmetric)
        x = inputs(net, z)
        residual = labels * sign - base
        history, mask, ref = canonical(calibration, params, symmetric)
        cal = inputs(net, history)
        for arm in ARMS:
            use, key = unpack(arm)
            if symmetric != use:
                continue
            theta = y.fit(x, residual, key)
            extra = (
                az.contrasts(*cal, torch.tensor(theta, dtype=g.DT), key).flatten(1) / 4
            )
            gates = {
                kind: fit_gate(
                    history,
                    ref * mask.square(),
                    (ref + extra) * mask.square(),
                    target * mask,
                    kind,
                )
                for kind in REQUESTS
            }
            models[arm] = {"theta": theta, "gates": gates}
    return {
        "env": env,
        "initial": initial,
        "seed": seed,
        "base": {m: v.tolist() for m, v in params.items()},
        "models": models,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            {seed_for(e, i): train(e, i) for e in FOLDS for i in SEEDS},
            allow_nan=False,
            sort_keys=True,
        )
    )
