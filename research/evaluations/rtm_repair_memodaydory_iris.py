"""IRIS. Bound each change while keeping the original memory for withdrawal."""

import json

import rtm_repair_memodaydory_aperture as a
import torch
from rtm_repair_memodaydory_aperture import b, cv, g, s, y

TRAIN = ("bounded", "free", "nonlinear", "output")
ARMS = ("quadratic", *TRAIN)
CONTROL = ("stream", "remove", "reverse")
LIMIT = 1 / 8


def bounded(base, proposal):
    return (base + proposal).clamp(-LIMIT, LIMIT) - base.clamp(-LIMIT, LIMIT)


def factors(data, theta, key):
    _, mem, side = data
    strength, left, right = s.factors(torch.cat((mem.x, side), 1), theta, key)
    return strength[:, 0, None, None], left[:, :, 0], right[:, :, 0]


def matrix(base, terms, key):
    alpha, u, v = terms
    trial = alpha[:, :, :, None] * u[None, :, :, None] * v[None, :, None, :]
    return trial if key == "free" else bounded(base, trial)


def stream(base, q, terms):
    alpha, u, v = terms
    total = torch.zeros_like(q.offset)
    for j in range(base.size(-2)):
        row = base[:, :, j, :]
        proposed = alpha * u[None, :, j, None] * v[None]
        total = total + (row + bounded(row, proposed)) * q.direction[:, :, j, None]
    return total + q.offset


def read(data, theta, key, inspect=False):
    net, mem, side = data
    if key in ("nonlinear", "output"):
        return a.prediction(data, theta, key)
    if key not in ("bounded", "free", *CONTROL):
        raise ValueError("unrecognized path")
    base = mem.previous.state
    terms = factors(data, theta, key)
    if key != "stream":
        delta = matrix(base, terms, key)
        state = base + delta

    def project(q):
        if key == "stream":
            return stream(base, q, terms)
        return q.offset + (state * q.direction[..., None]).sum(-2)

    first = g.end(net, mem, project(mem))
    route = s.redirect(first, side, theta, key)
    q = s.next_query(net, mem, s.position(net, route))
    second = g.end(net, q, project(q))
    v = torch.cat((second, route[:, None], torch.ones_like(route[:, None])), 1)
    correction = v @ theta[76:].view(10, 4)
    if inspect and key != "stream":
        return {
            "delta": delta,
            "state": state,
            "direction": q.direction,
            "correction": correction,
        }
    return correction


@torch.enable_grad()
def fit(data, labels, mass, key):
    theta = (0.12 * torch.arange(1, 117, dtype=g.DT).square().sin()).requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=0.025, foreach=False)
    for _ in range(48):
        optimizer.zero_grad(set_to_none=True)
        diff = read(data, theta, key) - 4 * labels
        loss = mass @ diff.square().mean(1) / mass.sum()
        loss.backward()
        optimizer.step()
    g.require(bool(torch.isfinite(theta).all()), "unstable")
    return theta.detach().tolist()


def train(env, i):
    seed = 1642000 + 10 * env + i
    freq, target, d = a.observed(env, seed)
    mass = a.mass(d)
    w = torch.cat((mass.sum(1), mass.sum(2)), 1).flatten() / 2
    x, e = a.support(freq)
    features = a.design(x, e, "quadratic")
    labels = target.repeat_interleave(5, 0)
    base = cv.ridge(features, labels, w)
    residual = labels - y.apply(features, base)
    data = a.inputs(g.network(seed), x, e)
    return {
        "seed": seed,
        "env": env,
        "initial": i,
        "base": base.tolist(),
        "weights": {key: fit(data, residual, w, key) for key in TRAIN},
    }


if __name__ == "__main__":
    a.setup()
    print(
        json.dumps(
            [train(e, i) for e in b.FOLDS for i in (1, 2)],
            sort_keys=True,
            allow_nan=False,
        )
    )
