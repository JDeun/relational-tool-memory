"""Value a second request by the next device's query accuracy, before seeing it."""

import json

import numpy as np
import rtm_repair_memodaydory_brownsnipe as g

b, c, z = g.b, g.c, g.z
SEEDS = range(111301001, 111301005)


def emissions(k, bits, eps):
    law = (k[g.f.index(bits)] @ g.P.T)[:, g.d.U]
    return eps / 16 + (1 - eps) * law


def table(k, bits, p, eps):
    return eps / 16 + (1 - eps) * g.fit.t.tables(k, p @ g.P, bits)


def reference(net, k, wires, eps, rng):
    dev, obs = g.draw(rng, 64, wires, 22)
    first = g.start(rng, dev)
    record = z.execute(dev, first, first.j)
    q = b.e.posterior(net, record)[1]
    t = b.t.target(net, dev.task)
    return (
        t.transpose(0, 2, 1) @ (q[:, :, None] * 16 * emissions(k, obs, eps))
    ).reshape(-1, 35)


def forecast(joint, state, h, r):
    p = state.sum(0)
    bridge = np.divide(state, p, out=np.zeros_like(state), where=p > 0)
    original = joint @ bridge.T
    return (1 - h) * joint + h * (
        (1 - r) * joint.sum(-1, keepdims=True) * g.before.FAMILY + r * original
    )


def requests(net, k, dev, obs, event, state, params, ref):
    h, r = g.before.rule(params["pair"], True)
    eps = params["eps"]
    p = state.sum(0)
    q = b.e.posterior(net, event)[1]
    joint = q[:, :, None] * emissions(k, obs, eps) * p
    joint /= joint.sum((1, 2), keepdims=True)
    post = joint.sum(2)
    tab = table(k, obs, p[None], eps)
    assert abs(post - g.d.norm(q * tab[:, g.d.U])).max() < 1e-10
    possible = b.t.possible(net, event)
    now = b.t.utility(post, dev.task, net, possible)
    mass = possible.reshape(len(q), 24, 96) @ joint
    raw = forecast(mass, state, h, r)
    assert abs(raw.reshape(len(q), 8, 3, 35).sum((2, 3)) - 1).max() < 1e-10
    target = (raw @ ref.T).reshape(len(q), 8, 3, len(ref))
    gain = 0.935 / 2 * (abs(target).sum(2) - abs(target.sum(2))).mean(2)
    assert gain.min() > -1e-10
    return [event.j, b.t.choose(event, now), b.t.choose(event, now + gain)], tab


def grade(net, dev, record, tab):
    truth, side, seen = c.query(dev, dev.task)
    val = c.take(b.decode(net, record, tab).round(12), dev.task)
    ok = c.infer(val, side, seen) == truth
    signed = truth.prod(2) * val
    match = np.take_along_axis(truth, side[:, :, None], 2)[:, :, 0] == seen
    prob = np.where(match, 0.935, 0.065) * (1 + signed) / 2
    return [
        int(ok[:, :, 0].sum()),
        int(ok[:, :, 1].sum()),
        int(ok.all(2).sum()),
        float(-np.log(np.clip(prob, 1.0e-15, 1.0)).sum()),
    ]


def branch(net, k, wires, rng, prior, params, ref, mode, nextmode):
    eps = params["eps"]
    h, r = g.before.rule(params["pair"], True)
    state = g.before.predict(prior, h, r, g.before.FAMILY)
    dev, obs = g.draw(rng, 16, wires, mode)
    event = g.start(rng, dev)
    actions, tab = requests(net, k, dev, obs, event, state, params, ref)
    # Only now draw an independent follow-up, shared by all three branches.
    future, bits = g.draw(rng, 16, wires, nextmode)
    before = g.start(rng, future)
    log = z.execute(future, before, before.j)
    row = []
    for j in actions:
        record = z.execute(dev, event, j)
        likelihood = g.evidence(net, k, record, obs) * 16 * (1 - eps) + eps
        mass = likelihood * state.sum(0)
        law = forecast(mass / mass.sum(1, keepdims=True), state, h, r)
        nxt = table(k, bits, law, eps)
        score = grade(net, dev, record, tab)
        follow = grade(net, future, log, nxt)
        row.append([*score, *follow, int((j != actions[1]).sum())])
    return row


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = g.train(rng)
    k, wires = g.f.kernel(rho), g.links(rng)
    params = g.trainparams(net, k, wires, rng)
    ref = reference(net, k, wires, params["eps"], rng)
    out = []
    for u, v in g.PATHS:
        old, notes = g.history(rng, wires, u)
        prior = g.reset(g.prior(net, k, old, notes), 35)
        blocks = []
        for prev, now, nxt in [(u, 22, u), (u, v, v), (u, u, u), (v, v, u)]:
            dev, obs = g.draw(rng, 16, wires, prev)
            e = g.start(rng, dev)
            state = g.scan(
                prior,
                g.evidence(net, k, z.execute(dev, e, e.j), obs),
                params["pair"],
                params["eps"],
            )[1]
            blocks.append(branch(net, k, wires, rng, state, params, ref, now, nxt))
        out.append(blocks)
    return {"rows": out, "params": params}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
