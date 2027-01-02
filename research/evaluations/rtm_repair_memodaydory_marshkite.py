"""Form a conditional output coupling before seeing either new output."""

import json

import numpy as np
import rtm_repair_memodaydory_fieldskua as a
import rtm_repair_memodaydory_harborkite as d
import torch

m, c, f, vec = a.m, a.c, d.f, d.vec
SEEDS = range(73701001, 73701004)
WRITES = ("early", "late")
MODES = (*WRITES, "linear_nn", "deep")


def pack(h, task):
    x = vec(m.features(h)["active"])
    return (
        x[:, [0, 3, 6, 9]],
        x[:, [1, 2, 4, 5, 7, 8, 10, 11]],
        torch.tensor(task.ravel()),
    )


def init(rng):
    return [vec(rng.normal(0, 0.12, size=s)) for s in ((4, 8), (8, 8), (8, 3))]


def hidden(base, x, y, p, mode, external=False):
    net, cache = base
    passive = x @ p[0]
    response = y @ p[1]
    joint = passive + response
    if mode in WRITES:
        i = WRITES.index(mode)
        rows = cache[i] + torch.stack((passive, response, joint), 1)
        for j in range(i + 1, 3):
            rows = d.explicit(net, rows, j) if external else net.layer(rows, j)
        joint = rows[:, -1] - cache[2][:, -1]
    elif mode == "deep":
        joint = torch.tanh(joint)
    elif mode == "output":
        joint = (cache[2][:, -1] + joint) - cache[2][:, -1]
    else:
        assert mode == "linear_nn"
    return joint


def scalar(h, p, task):
    return torch.tanh((h @ p[2]).gather(1, task[:, None])[:, 0])


def learn(base, data, target, start, ix, mode):
    p = [v.clone().requires_grad_() for v in start]
    opt = torch.optim.Adam(p, lr=0.015)
    for i in ix:
        opt.zero_grad(set_to_none=True)
        x, y, task = [v[i] for v in data]
        h = hidden(base, x, y, p, mode)
        loss = (scalar(h, p, task) - target[i]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def fit(seed, rng, modes=MODES):
    model, h, q, y = a.train(rng)
    net, _, _, batch, main = f.core.foundation(seed, rng, 128)
    base = f.backbone(net)
    start = init(rng)
    ix = (batch % 512) * 4 + torch.tensor(rng.integers(4, size=tuple(batch.shape)))
    data = pack(h, q)
    bank = {k: learn(base, data, vec(y.ravel()), start, ix, k) for k in modes}
    return model, base, bank, f.core.check(net, main)


def prior(system, h, q):
    model, base, bank, _ = system
    scores = m.predict(h, q, model[0]) | a.infer(model[1], h, q)[0]
    x, y, task = pack(h, q)
    for k, p in bank.items():
        v = hidden(base, x, y, p, k)
        out = {k: v}
        if k in WRITES:
            exact = hidden(base, x, y, p, k, True)
            assert torch.equal(exact, v)
            out.update(
                {
                    k + "_expanded": exact,
                    k + "_neg": -v,
                    k + "_swapped": v.roll(4, 0),
                    k + "_onlyp": hidden(base, x, y * 0, p, k),
                    k + "_force": hidden(base, x * 0, y, p, k),
                }
            )
        if k == "linear_nn":
            out["output"] = hidden(base, x, y, p, "output")
            assert torch.allclose(out["output"], v, rtol=0, atol=1.0e-12)
        for name, row in out.items():
            scores[name] = scalar(row, p, task).numpy().reshape(q.shape)
    return scores


def trial(seed):
    rng = np.random.default_rng(seed)
    system = fit(seed, rng)
    out = []
    for i in range(len(c.TEST)):
        w = c.draw(rng, 128, i)
        scores = prior(system, m.evidence(c.record(w)), w.task)
        grade = m.grade(w.task, c.query(w), scores)
        for k in WRITES:
            assert grade[k] == grade[k + "_expanded"]
        out.append(grade)
    return {"general": system[3], "env": out}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
