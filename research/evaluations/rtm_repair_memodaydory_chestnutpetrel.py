"""Read both pending vectors from distinct rows in one frozen sequence."""

import json

import numpy as np
import rtm_repair_memodaydory_bloomtern as b
import rtm_repair_memodaydory_garnetdove as r
import torch

f, c, e, d, t, vec = r.f, r.c, r.e, r.d, b.t, b.vec
SEEDS = range(80901001, 80901004)
MODES = ("late", "early", "split", "linear_nn", "deep")


def data(dev, net, mat):
    s = d.posterior(c.prefix(dev), net)
    t0 = e.moments(s, mat)
    plan = e.choose(e.grid(t0), True)
    buf = r.compress(t0, plan)
    _i, y, _j, z = f.execute(dev, plan, 0.9)
    p = r.next_state(buf, y)
    goal = r.read(p, z)
    items = (
        p[:, :12].reshape(-1, 3),
        p[:, 12:24].reshape(-1, 3),
        np.repeat(p[:, 24], 4)[:, None],
        np.repeat(z, 4)[:, None],
    )
    return tuple(map(vec, items)), vec(goal.reshape(-1, 3))


def predict(base, inputs, params, key, expanded=False):
    if key not in ("late", "early"):
        return b.predict(base, inputs, params, "late" if key == "split" else key)
    net, cache = base
    u, v, mu, z = inputs
    a, cross = u @ params[0], v @ params[1]
    idx = int(key == "late")
    rows = cache[idx] + torch.stack((a, cross, a + cross), 1)
    for layer in range(idx + 1, 3):
        rows = t.d.explicit(net, rows, layer) if expanded else net.layer(rows, layer)
    diff = rows - cache[2]
    return b.resolve(diff[:, 0], diff[:, 1], mu, z, params)


def learn(base, inputs, target, initial, ix, key):
    params = [q.clone().requires_grad_() for q in initial]
    opt = torch.optim.Adam(params, lr=0.025)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        out = predict(base, [v[i] for v in inputs], params, key)
        loss = (out - target[i]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [q.detach() for q in params]


def fit(seed, rng):
    param = d.train(rng)
    mat = e.matrix(param)
    inputs, target = data(f.mix(rng, 50), param, mat)
    net, _, _, batch, main = t.f.core.foundation(seed, rng, 128)
    base = t.f.backbone(net)
    ix = (batch % 500) * 4 + torch.tensor(rng.integers(4, size=tuple(batch.shape)))
    initial = b.init(rng)
    bank = {k: learn(base, inputs, target, initial, ix, k) for k in MODES}
    return param, mat, base, bank, t.f.core.check(net, main)


def assess(w, system):
    param, mat, base, bank, _ = system
    inputs, target = data(w, param, mat)
    u, v, mu, y = inputs
    table = {k: predict(base, inputs, q, k) for k, q in bank.items()}
    q = bank["late"]
    table["exact"] = target
    table["expanded"] = predict(base, inputs, q, "late", True)
    table["output"] = predict(base, inputs, bank["linear_nn"], "output")
    table["hide"] = predict(base, (u, v, mu, y * 0), q, "late")
    table["remove"] = torch.zeros_like(target)
    table["negative"] = -table["late"]
    table["swap"] = table["late"].roll(4, 0)
    assert torch.equal(table["late"], table["expanded"])
    assert torch.allclose(table["linear_nn"], table["output"], atol=1.0e-11, rtol=0)
    scores = {k: v.numpy().reshape(-1, 12).clip(-1, 1) for k, v in table.items()}
    err = {k: round(float((table[k] - target).square().mean()), 11) for k in MODES}
    return {
        "scores": d.grade(w, scores, "exact"),
        "error": err,
        "received": int(abs(y).sum() / 4),
    }


def margin(env):
    def counts(key):
        return np.array([s["scores"][key][:3] for s in env])

    def diff(key):
        d = counts("late") - counts(key)
        total = d.sum(0)
        return [total.tolist(), (total - d).min(0).tolist()]

    return {k: diff(k) for k in env[0]["scores"]}


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    env = [assess(c.draw(rng, 96, k), system) for k in range(c.NENV)]
    return {"env": env, "general": system[-1], "margin": margin(env)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
