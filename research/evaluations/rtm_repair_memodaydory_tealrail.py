"""Train only on selected interventions, then score disjoint histories."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_marblekiwi as m
import torch

gen, fit, b = m.gen, m.fit, m.b
SEEDS = range(102101001, 102101005)
GRID = list(product([1.0, 0.5, 1.5], [0.0, -1.0, 1.0]))
TEMP = [1.0, 0.25, 0.5, 0.75, 1.25, 1.5, 1.75, 2.0, 2.25]


def anchor(p):
    return 0.5 * p + 0.5 / 22


def work(system, rng, pairs):
    _base, _head, _, net, rho, k, wires = system
    rows = []
    for u, v in pairs:
        old, g = gen.history(rng, wires, u)
        p = gen.prior(net, k, old, g)
        state = p
        for mode in [u, v, np.where(np.arange(16) < rng.integers(1, 16), v, u)]:
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            weights = fit.pool.priors(
                "group", state, p, gen.evidence(net, k, event, obs), anchor(p)
            )
            record = fit.z.execute(dev, event, event.j)
            q, lik = fit.extract(net, event, record)
            state = fit.pool.settle(
                "group", state, gen.evidence(net, k, record, obs), anchor(p)
            )
            rows.append((weights, obs, x, cue, args, plain, q, lik))
    p, obs, x, cue, args, plain, q, lik = zip(*rows, strict=True)
    p = np.vstack(p)
    bits = torch.cat(cue).numpy()
    tab = fit.t.tables(k, p @ gen.P, np.vstack(obs))
    tree = fit.t.tree(p @ gen.P @ k[15].T, bits)
    return {
        "tab": tab,
        "tree": tree,
        "feat": m.features(p, rho),
        "bits": bits,
        "post": np.vstack(q),
        "lik": np.vstack(lik),
        "x": torch.cat(x),
        "plain": torch.cat(plain),
        "args": tuple(torch.cat(v) for v in zip(*args, strict=True)),
    }


def order(x):
    return m.ORDER[np.rint(x[:, 0, 0] * 12).astype(int) - 1]


def encode(x, params):
    scale, gain = np.asarray(params)[order(x) - 2].T
    val = x.copy()
    val[:, :, 1] *= scale[:, None]
    return b.vec(val), b.vec(gain[:, None, None])


def losses(data, tab):
    r = b.d.norm(data["post"] * tab[:, b.d.U])
    return -np.log((r * data["lik"]).sum(1))


def grid(data):
    feat = data["feat"]
    s = m.f.prefix(data["args"])[0]
    loss = []
    for pair in GRID:
        val, gain = encode(feat, [pair] * 3)
        y = m.tail(data["args"], s, val, gain)[1]
        loss.append(losses(data, m.read(y.numpy(), data["bits"])))
    loss = np.array(loss)

    def pick(x, choices):
        return choices[x.mean(1).round(13).argmin()]

    def split(n):
        sub = loss[:, :n]
        group = order(feat[:n])
        return [
            pick(sub[:, group == j] if np.any(group == j) else sub, GRID)
            for j in (2, 3, 4)
        ]

    params = {
        "small": split(288),
        "full": split(len(feat)),
        "pool": [pick(loss, GRID)] * 3,
    }
    params["memory"] = [[1 + 0.25 * (r - 1), 0.25 * g] for r, g in params["full"]]
    params["fixed"] = [(1.0, 0.0)] * 3
    for k in ("tab", "tree"):
        params[k] = pick(
            np.array([losses(data, fit.scaled(data[k], a)) for a in TEMP]), TEMP
        )
    return params


def calibrate(system, rng):
    choices = [
        p for p in product(range(22), repeat=2) if p[0] != p[1] and p not in gen.PATHS
    ]
    return grid(
        work(
            system,
            rng,
            [choices[j] for j in rng.choice(len(choices), 24, replace=False)],
        )
    )


def assess(system, data, params):
    base, head = system[:2]
    feat, bits, args = (data[k] for k in ("feat", "bits", "args"))
    tables = {}
    errors = []
    for name in ("small", "pool", "full", "memory", "fixed"):
        val, gain = encode(feat, params[name])
        out, y = m.circuit(args, val, gain)
        _, u = m.circuit(args, val, gain, True)
        pred = fit.a.replay(base, data["x"], out) @ head
        target = data["plain"] @ head
        assert torch.equal(pred.sign(), target.sign())
        errors.extend([float(abs(pred - target).max()), float(abs(y - u).max())])
        tables[name] = m.read(y.numpy(), bits)
        if name == "memory":
            tables["no_feedback"] = m.read(val.numpy(), bits)
            tables["external"] = m.read(u.numpy(), bits)
    tables.update(
        raw=data["tab"],
        adapter=data["tree"],
        calibrated=fit.scaled(data["tab"], params["tab"]),
        tree=fit.scaled(data["tree"], params["tree"]),
        remove=np.full_like(data["tab"], 1 / 16),
    )
    assert max(errors) < 1.0e-10
    return {k: float(losses(data, t).mean()) for k, t in tables.items()}, max(errors)


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = calibrate(system, rng)
        scores, err = assess(system, work(system, rng, gen.PATHS), params)
    return {"params": params, "test": scores, "error": err}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
