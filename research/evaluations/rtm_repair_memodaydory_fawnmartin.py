"""Pre-action residual writes trained from one logged measurement per incident."""

import json

import numpy as np
import rtm_repair_memodaydory_fawnfinch as f
import rtm_repair_memodaydory_stormfinch as s
import torch

w, c, d, core = s.w, s.c, s.d, f.core
SEEDS = range(68101001, 68101003)
MODES = ("early", "middle", "split", "recurrent", "mlp")


def tensor(o, x):
    z = o.events[:, :, 2] * 2 - 1
    side = np.column_stack([z, o.events[:, :, 0]])
    return f.events(o, np.full(len(x), 2)), f.vec(side), f.vec(x)


def delta(base, x, params, mode, scale=(1, 1)):
    if scale == (0, 0):
        return torch.zeros(len(x[0]), dtype=x[0].dtype)
    state = f.hidden(base, x, params, "direct" if mode == "recurrent" else mode, scale)
    if mode in (*MODES[:3], "output"):
        state = state - base[1][2][:, -1]
    return 0.08 * torch.tanh((state @ params[5])[:, 0])


def learn(base, x, y, init, batches, mode):
    params = [v.clone().requires_grad_() for v in init]
    opt = torch.optim.Adam(params, lr=0.015)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        pred = delta(base, [z[i] for z in x], params, mode)
        ((pred - y[i]) ** 2).mean().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [v.detach() for v in params]


def fit(rng, seed, modes=MODES):
    m, o, t, weights = s.train(rng)
    net, _, _, batches, main = core.foundation(seed, rng)
    base = f.backbone(net)
    x = tensor(o, t[0])
    y = f.vec(s.target(t))
    init = [
        f.vec(rng.normal(0, 0.09, size=shape))
        for shape in [(8, 8)] * 3 + [(4, 8), (t[0].shape[1], 8), (8, 1)]
    ]
    ix = 3 * batches + torch.tensor(rng.integers(3, size=tuple(batches.shape)))
    params = {mode: learn(base, x, y, init, ix, mode) for mode in modes}
    if "recurrent" in params:
        params["output"] = params["recurrent"]
    return (m, weights, base, params), core.check(net, main)


def policies(system, o, p, l):
    _, b, base, bank = system
    a = s.actions(b, o, p, l)
    x, q = s.features(o, p, l)
    data = tensor(o, x)
    for mode, params in bank.items():
        for suffix, scale in (
            core.v.ABLATE if mode in MODES[:3] else {"": (1, 1)}
        ).items():
            adjust = delta(base, data, params, mode, scale).numpy()
            assert np.max(abs(adjust)) <= 0.08
            a[mode + suffix] = d.choose(np.column_stack((q[:, 0], q[:, 1] + adjust)))
    if "output" in a:
        assert np.array_equal(a["output"], a["recurrent"])
    for mode in MODES[:3]:
        if mode in bank:
            assert np.array_equal(a[mode + "_off"], a["pair"])
    return a


def evaluate(system, rng, e):
    o, z = w.panel(rng, e, 256)
    p, l = d.decode(system[0], o)
    a = policies(system, o, p, l)
    return d.score(o, z, a, d.observe(o, z, p, l, a))


def trial(seed):
    rng = np.random.default_rng(seed)
    system, general = fit(rng, seed)
    return {"general": general, "env": [evaluate(system, rng, e) for e in range(4)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
