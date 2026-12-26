"""APERTURE. Let the first read steer a second rank-one update and its query."""

import json

import rtm_repair_memodaydory_canvas as cv
import torch
from rtm_repair_memodaydory_canvas import az, b, g, k, m, y

s = az.s
TRAIN = ("serial", "parallel", "nonlinear", "output")
ARMS = ("linear", "quadratic", *TRAIN)
CONTROL = ("exact", "literal", "remove", "reverse", "one", "blocked")
# Rows correspond to D=+1,-1. Columns report ++, conflict, --.
CHANNEL = torch.tensor([[43, 14, 7], [7, 14, 43]], dtype=g.DT) / 64
SIGNAL = torch.tensor([0.72, 0, -0.72, 1, -1], dtype=g.DT)


def observed(env, seed, calibrate=False):
    rng = torch.Generator().manual_seed(seed * 100 + (21 if calibrate else 11))
    pool = b.sources(env)
    grid = pool[torch.randint(len(pool), (1024 if calibrate else 512,), generator=rng)]
    freq = k.counts(y.log(grid, 8, rng))
    target = y.empirical(k.counts(y.log(grid, 128, rng)))
    x, z = m.verify(grid, 128, rng)
    d = (1 - 2 * (x ^ z)).double().mean(1)
    return freq, target, d


def mass(d):
    prior = torch.stack([(1 + d) / 2, (1 - d) / 2], 1)
    return prior[:, :, None] * CHANNEL


def support(freq):
    return freq.repeat_interleave(5, 0), SIGNAL.repeat(len(freq))


def design(freq, e, key):
    x = freq / 8
    side = e[:, None]
    parts = [x, side, side.square(), side * x]
    if key == "quadratic":
        i, j = torch.triu_indices(6, 6)
        parts.extend([x[:, i] * x[:, j], side.square() * x])
    return torch.cat(parts, 1)


def inputs(net, freq, e):
    x, _ = k.features(freq)
    side = torch.stack((e, e.abs(), x[:, 1] * e, torch.ones_like(e)), 1)
    return net, g.memory(net, x), side


def prediction(inputs, theta, key, details=False):
    net, mem, side = inputs
    if key in ("nonlinear", "output", "parallel"):
        return az.decode(
            az.read(net, mem, side, theta, "matrix" if key == "parallel" else key),
            theta,
        ).flatten(1)
    if key not in ("serial", *CONTROL):
        raise ValueError("unknown comparator")
    code = torch.cat((mem.x, side), 1)
    amp, left, right = s.factors(code, theta, key)
    before = mem.previous.state
    zero = torch.zeros_like(amp[:, 0])
    route_key = "noFeedback" if key == "blocked" else key

    def step(q, a, slot):
        parts = (a, left, right)
        # The direct form does not materialize either update.
        state = before if key == "exact" else before + s.materialize(parts)
        return s.read(net, q, state, parts, slot), state

    first, w1 = step(mem, torch.stack((amp[:, 0], zero), 1), key)
    route = s.redirect(first, side, theta, route_key)
    slot = s.position(net, route)
    q = mem._replace(slot=slot) if key == "literal" else s.next_query(net, mem, slot)
    strength = zero if key == "one" else amp[:, 1] * route
    second, w2 = step(q, torch.stack((amp[:, 0], strength), 1), key)
    vector = torch.cat([second, route[:, None], torch.ones_like(route[:, None])], 1)
    residual = vector @ theta[76:].view(10, 4)
    if details:
        return {
            "state1": w1,
            "state2": w2,
            "first": first,
            "query": q.direction,
            "second": second,
            "correction": residual,
        }
    return residual


@torch.enable_grad()
def fit(data, target, weights, key):
    theta = (0.12 * torch.arange(1, 117, dtype=g.DT).square().sin()).requires_grad_()
    opt = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(64):
        opt.zero_grad(set_to_none=True)
        diff = prediction(data, theta, key) - 4 * target
        loss = weights @ diff.square().mean(1) / weights.sum()
        loss.backward()
        opt.step()
    g.require(bool(theta.isfinite().all()), "invalid fit")
    return theta.detach().tolist()


def train(env, init):
    seed = 1641000 + env * 10 + init
    freq, target, d = observed(env, seed)
    p = mass(d)
    weights = torch.cat((p.sum(1), p.sum(2)), 1).flatten() / 2
    g.require(abs(float(weights.sum()) - len(freq)) < 1e-10, "training weights")
    freq, e = support(freq)
    labels = target.repeat_interleave(5, 0)
    base = {
        k: cv.ridge(design(freq, e, k), labels, weights)
        for k in ("linear", "quadratic")
    }
    residual = labels - y.apply(design(freq, e, "linear"), base["linear"])
    data = inputs(g.network(seed), freq, e)
    return {
        "env": env,
        "initial": init,
        "seed": seed,
        "weights": {
            **{k: v.tolist() for k, v in base.items()},
            **{k: fit(data, residual, weights, k) for k in TRAIN},
        },
    }


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


if __name__ == "__main__":
    setup()
    print(
        json.dumps(
            [train(env, i) for env in b.FOLDS for i in (1, 2)],
            allow_nan=False,
            sort_keys=True,
        )
    )
