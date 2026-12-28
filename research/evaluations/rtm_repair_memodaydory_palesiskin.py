"""Train the second-probe decision on simulated training interventions only."""

import json

import numpy as np
import rtm_repair_memodaydory_seaoriel as old

g, b, z, layer, law, control = old.g, old.b, old.z, old.layer, old.law, old.control
c = g.c
SEEDS = range(117501001, 117501005)
RATES = (0.025, 0.095, 0.195, 0.295)
SINGLE = (
    (22, 2, 8),
    (4, 6, 14),
    (1, 13, 22),
    (19, 22, 21),
    (10, 3, 15),
    (7, 0, 17),
    (5, 18, 12),
    (22, 14, 9),
    (11, 16, 2),
    (8, 10, 22),
    (20, 11, 15),
    (6, 4, 0),
)
DOUBLE = tuple((23 + i, 23 + (i + 7) % 12, 23 + (i + 4) % 12) for i in range(12))
GRID = (0.0, 0.025, -0.025, 0.075, -0.075)
COEF = sorted([(a, d) for a in GRID for d in GRID], key=lambda t: abs(t[0]) + abs(t[1]))
NAMES = ("adaptive", "fitted", "policy", "constant_policy", "fixed", "one")


def paths(reverse):
    return DOUBLE if reverse else SINGLE


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.55, 0.8, 1.0], len(event.i)))


def features(net, post, event):
    a = net.rate[b.e.FLIP]
    m = net.probe[b.e.FLIP]
    p = post @ a
    mean = (post @ (a * m)) / p
    var = np.maximum(0.0, post @ (a * m * m) / p - mean**2)
    return np.stack([p * event.due[:, None], var], -1), mean


def policy(net, post, event, score, coef):
    cols, mu = features(net, post, event)
    return score + cols @ coef, cols[:, :, 0], mu


def base_scores(net, post, dev, event):
    return g.d0.util.contraction(post, dev.task, net, event, False)[0]


def count(dev, log, net, tab):
    truth, side, seen = c.query(dev, dev.task)
    ok = (
        c.infer(c.take(b.decode(net, log, tab).round(12), dev.task), side, seen)
        == truth
    )
    return ok


def switch(net, k, wires, rng, rate, reverse):
    source = law.trainset(net, k, wires, rng, reverse, rate)
    data = []
    for old0, _, batches in source:
        rows = []
        for dev, obs, _, log, _ in batches:
            event = pressure(log._replace(z=np.full_like(log.z, c.CANCEL)), rng)
            record = z.execute(dev, event, event.j)
            rows.append((dev, obs, event, g.evidence(net, k, record, obs)))
        data.append((old0, np.vstack([r[-1] for r in rows]), rows))
    return data


def table(net, k, weights, obs, params):
    eps = params["eps"]
    return (1 - eps) * g.fit.t.tables(k, weights @ g.P, obs) + eps / 16


def fit(net, k, wires, rng, rate, reverse):
    data = switch(net, k, wires, rng, rate, reverse)
    par = law.fit(data, False)
    hits = np.zeros(len(COEF), int)
    for old0, like, rows in data:
        p, h, _, _ = law.advance(law.start(old0, par), like, par)
        mix = law.mix(p, h)
        for j, (dev, obs, event, _) in enumerate(rows):
            tab = table(net, k, mix[j * 16 : j * 16 + 16], obs, par)
            post = control.posterior(net, event, tab)
            value = base_scores(net, post, dev, event)
            features0 = features(net, post, event)[0]
            actions = np.arange(8)[None, :] // 2 != event.i[:, None] // 2
            scores = (value[:, :, None] + features0 @ np.array(COEF).T).round(12)
            choice = np.where(actions[:, :, None], scores, -np.inf).argmax(1)
            success = np.zeros((16, 8), int)
            for act in np.where(actions)[1].reshape(16, 6).T:
                log = z.execute(dev, event, act)
                success[np.arange(16), act] = count(dev, log, net, tab).all(-1).sum(1)
            hits += success[np.arange(16)[:, None], choice].sum(0)
    par["coef"] = COEF[hits.argmax()]
    par["training"] = [int(hits[0]), int(hits.max())]
    return par


def likelihood(p, mu, j, response):
    i = np.arange(len(j))
    a = p[i, j]
    return np.where(response == 0, 1 - a, a * (1 + mu[i, j] * response) / 2)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    net, rho = g.train(rng)
    k = g.f.kernel(rho)
    out = []
    for rev in (False, True):
        wires = g.links(rng)
        par = fit(net, k, wires, rng, rate, rev)
        rows = []
        for u, v, w in paths(rev):
            rec, hist = layer.history(rng, wires, u, rate)
            state = law.start(g.evidence(net, k, rec, hist), par)
            states = dict.fromkeys(NAMES, state)
            total = np.zeros((len(NAMES), 6))
            for mode in (u, v, w, u):
                dev, obs = layer.data.draw(rng, wires, mode, rate)
                event = pressure(g.start(rng, dev), rng)
                first = g.evidence(net, k, event, obs)
                for i, n in enumerate(NAMES):
                    state = states[n]
                    p, h, _, _ = law.advance(state, first, par)
                    name = (
                        "fitted"
                        if n in ("fitted", "constant_policy")
                        else "one"
                        if n == "one"
                        else "adaptive"
                    )
                    tab = table(net, k, law.mix(p, law.trust(par, h, name)), obs, par)
                    post = control.posterior(net, event, tab)
                    coef = par["coef"] if "policy" in n else (0.0, 0.0)
                    score, a, mu = policy(
                        net, post, event, base_scores(net, post, dev, event), coef
                    )
                    j = event.j if n == "fixed" else b.t.choose(event, score)
                    log = z.execute(dev, event, j)
                    ok = count(dev, log, net, tab)
                    states[n] = law.advance(state, g.evidence(net, k, log, obs), par)[2]
                    total[i] += [
                        ok[:, :, 0].sum(),
                        ok[:, :, 1].sum(),
                        ok.all(-1).sum(),
                        (log.z == 0).sum(),
                        -np.log(likelihood(a, mu, j, log.z)).sum(),
                        (1 - a[np.arange(16), j]).sum(),
                    ]
            rows.append(total.tolist())
        out.append({"params": par, "rows": rows})
    return out


def study(seeds=SEEDS):
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
