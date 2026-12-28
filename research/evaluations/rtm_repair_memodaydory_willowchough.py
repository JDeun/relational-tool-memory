"""Distil all three action-conditioned moments, enforcing a simultaneous sign reversal."""

import json

import numpy as np
import rtm_repair_memodaydory_marshkite as t
import torch

c, m, a, f, vec = t.c, t.m, t.a, t.f, t.vec
SEEDS = range(74501001, 74501004)
MODES = ("late", "deep", "linear_nn", "free", "raw")


def teacher(param, h):
    state = a.forward(param, h)[0]
    s = state @ a.SIGN
    v = (
        param[2][0]
        * s.transpose(0, 2, 1)
        @ np.array([[1, 1, -1], [1, -1, 1], [1, -1, -1]], float)
    )
    for k in range(3):
        compare = a.read(param, state, np.full((len(h), 4), k))[0]
        np.testing.assert_allclose(compare, v[:, :, k], rtol=0, atol=1.0e-12)
    return vec(v.reshape(-1, 3))


def predict(base, x, y, p, k, external=False):
    mode = "late" if k in ("raw", "free") else k
    if k == "free":
        out = t.hidden(base, x, y, p, mode)
    else:
        z = t.hidden(base, torch.cat((x, -x)), torch.cat((y, -y)), p, mode, external)
        pos, neg = z.chunk(2)
        out = (pos - neg) * 0.5
    return torch.tanh(out @ p[2])


def learn(base, data, target, start, ix, k):
    p = [z.clone().requires_grad_() for z in start]
    x, y, task = data
    opt = torch.optim.Adam(p, lr=0.015)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        scores = predict(base, x[i], y[i], p, k)
        if k == "raw":
            scores = scores.gather(1, task[i, None])[:, 0]
        loss = (scores - target[i]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [z.detach() for z in p]


def fit(seed, rng):
    model, h, q, y = a.train(rng)
    net, _, _, batch, main = f.core.foundation(seed, rng, 128)
    base = f.backbone(net)
    ix = (batch % 512) * 4 + torch.tensor(rng.integers(4, size=tuple(batch.shape)))
    start = t.init(rng)
    data = t.pack(h, q)
    label = teacher(model[1], h)
    bank = {
        k: learn(base, data, vec(y.ravel()) if k == "raw" else label, start, ix, k)
        for k in MODES
    }
    return model, base, bank, f.core.check(net, main)


def assess(system, w):
    model, base, bank, _ = system
    h = m.evidence(c.record(w))
    x, y, task = t.pack(h, w.task)
    table = {k: predict(base, x, y, p, k) for k, p in bank.items()}
    p = bank["late"]
    table["expand"] = predict(base, x, y, p, "late", True)
    table["neg"] = -table["late"]
    table["swap"] = table["late"].roll(4, 0)
    table["only_passive"] = predict(base, x, y * 0, p, "late")
    table["only_force"] = predict(base, x * 0, y, p, "late")
    table["output"] = predict(base, x, y, bank["linear_nn"], "output")
    assert torch.equal(table["late"], table["expand"])
    assert torch.equal(table["neg"], predict(base, -x, -y, p, "late"))
    assert torch.allclose(table["output"], table["linear_nn"], atol=1.0e-10, rtol=0)
    scores = {
        k: val.gather(1, task[:, None]).numpy().reshape(w.task.shape)
        for k, val in table.items()
    }
    target = teacher(model[1], h)
    diff = {k: round(float((table[k] - target).square().mean()), 10) for k in MODES}
    scores.update(m.predict(h, w.task, model[0]))
    scores.update(a.infer(model[1], h, w.task)[0])
    return {"scores": m.grade(w.task, c.query(w), scores), "error": diff}


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    return {
        "general": system[3],
        "env": [assess(system, c.draw(rng, 128, i)) for i in range(len(c.TEST))],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
