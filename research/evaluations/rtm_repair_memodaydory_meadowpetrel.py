"""Train changes from a single new device observation, then read the final state once."""

import json

import numpy as np
import rtm_repair_memodaydory_apricotheron as b
import rtm_repair_memodaydory_marshkite as t
import torch

o, h, m, vec = b.o, b.h, b.m, t.vec
SEEDS = range(76101001, 76101004)
MODES = {
    "post": "late",
    "both": "late",
    "change": "late",
    "linear_nn": "linear_nn",
    "deep": "deep",
}


def paired(w, param):
    return b.history(w, b.proposal(w, param))


def teacher(xs, param):
    values = []
    for x in xs:
        state = o.forward(x, param, 4, 0.1)[0]
        signed = (state @ o.a.SIGN).transpose(0, 2, 1)
        values.append(vec((signed @ o.effects(param[2])[1]).reshape(-1, 3)))
    return torch.stack(values)


def inputs(xs, q):
    return tuple(
        torch.stack(z) for z in zip(*(t.pack(x, q)[:2] for x in xs), strict=True)
    )


def penalty(pred, target, key):
    e = pred - target
    prior, post = e.unbind()
    loss = post.square().mean()
    if key != "post":
        loss = loss + 0.5 * prior.square().mean()
    if key not in ("post", "both"):
        loss = loss + (post - prior).square().mean()
    return loss


def learn(base, pack, target, start, ix, key):
    p = [z.clone().requires_grad_() for z in start]
    opt = torch.optim.Adam(p, lr=0.015)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        x, y = [v[:, i].flatten(0, 1) for v in pack]
        v = t.hidden(base, x, y, p, MODES[key])
        loss = penalty(torch.tanh(v @ p[2]).reshape(2, -1, 3), target[:, i], key)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def fit(seed, rng, keys=MODES):
    param, _ = o.y.train(rng)
    w = h.draw(rng, 512)
    xs = paired(w, param)
    direct = m.learn(xs[1], w.task, m.relation(h.query(w)))
    net, _, _, batch, main = t.f.core.foundation(seed, rng, 128)
    base = t.f.backbone(net)
    ix = (batch % 512) * 4 + torch.tensor(rng.integers(4, size=tuple(batch.shape)))
    start = t.init(rng)
    label = teacher(xs, param)
    data = inputs(xs, w.task)
    bank = {k: learn(base, data, label, start, ix, k) for k in keys}
    return param, direct, base, bank, t.f.core.check(net, main)


def assess(system, w):
    param, direct, base, bank, _ = system
    xs = paired(w, param)
    q = w.task
    x, y = inputs(xs, q)
    task = torch.tensor(q.ravel())[:, None]
    table = {}
    changes = {}
    target = teacher(xs, param).diff(dim=0)[0]
    for k, p in bank.items():
        v, z = [t.hidden(base, i, j, p, MODES[k]) for i, j in zip(x, y, strict=True)]
        before, after = [torch.tanh(z0 @ p[2]) for z0 in (v, z)]
        changes[k] = round(float((after - before - target).square().mean()), 12)
        table[k] = after
        if k == "change":
            table["masked"] = before
            table["reverse"] = -after
            table["swap"] = after.roll(4, 0)
            exact = t.hidden(base, x[1], y[1], p, "late", True)
            assert torch.equal(exact, z)
            table["expanded"] = torch.tanh(exact @ p[2])
        if k == "linear_nn":
            table["output"] = torch.tanh(t.hidden(base, x[1], y[1], p, "output") @ p[2])
    scores = {k: v.gather(1, task).numpy().reshape(q.shape) for k, v in table.items()}
    scores.update(m.predict(xs[1], q, direct))
    scores.update(o.compare(xs[1], param, q)[0])
    grade = m.grade(q, h.query(w), scores, "k3r0")
    assert grade["change"] == grade["expanded"]
    return {"scores": grade, "error": changes, "received": int(abs(xs[1][:, -1]).sum())}


def gates(env):
    keys = set(env[0]["scores"]) - {
        "post",
        "both",
        "change",
        "masked",
        "reverse",
        "swap",
    }

    def counts(k):
        return np.array([r["scores"][k][:3] for r in env])

    def margin(k):
        delta = counts("change") - counts(k)
        full = delta.sum(0)
        return [full.tolist(), (full - delta).min(0).tolist()]

    return {k: margin(k) for k in sorted(keys)}


def trial(seed):
    rng = np.random.default_rng(seed)
    sys = fit(seed, rng)
    env = [assess(sys, h.draw(rng, 128, i)) for i in range(10)]
    return {"general": sys[-1], "env": env, "margin": gates(env)}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
