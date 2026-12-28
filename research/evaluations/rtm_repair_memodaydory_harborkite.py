"""Persistent slot update through a frozen Dory layer, with an exact direct control."""

import json

import numpy as np
import rtm_repair_memodaydory_fawnfinch as f
import rtm_repair_memodaydory_sandfinch as s
import torch

r, w, d, vec = s.r, s.w, s.d, f.vec
SEEDS = range(70101001, 70101003)
WRITE = ("first", "second")
MODES = (*WRITE, "direct", "deep")


def explicit(net, x, j):
    path = f"model.layers.{j}."
    y = net.norm(x) * net.w[path + "norm.weight"]
    return x + net.mix(y, path + "mixer.", net.c["layer_types"][j])


def update(base, h, x, p, mode, external=False):
    net, cache = base
    prev = h @ p[0]
    val = x @ p[1]
    forget = torch.sigmoid(h @ p[2] + x @ p[3])
    mix = prev + val
    if mode in WRITE:
        i = WRITE.index(mode)
        rows = cache[i] + torch.stack((prev, val, mix), dim=1)
        y = explicit(net, rows, i + 1) if external else net.layer(rows, i + 1)
        mix = y[:, -1] - cache[i + 1][:, -1]
    elif mode == "deep":
        mix = torch.tanh(prev) + torch.tanh(val)
    elif mode == "output":
        mix = (cache[2][:, -1] + mix) - cache[2][:, -1]
    else:
        assert mode == "direct"
    return forget * h + (1 - forget) * torch.tanh(mix)


def states(base, hist, p, mode, external=False, start=None):
    h = hist.new_zeros((len(hist), 8)) if start is None else start
    seq = []
    for x in hist.unbind(1):
        h = update(base, h, x, p, mode, external)
        seq.append(h)
    return torch.stack(seq, 1)


def logits(h, sign, ref, p):
    features = torch.cat((h, h * sign[:, :1], h * sign[:, 1:]), dim=1)
    return ref.log() + features @ p[4]


def learn(base, data, y, init, batches, mode):
    p = [v.clone().requires_grad_() for v in init]
    opt = torch.optim.Adam(p, lr=0.018)
    for i in batches:
        opt.zero_grad(set_to_none=True)
        hist, sign, prior = [v[i] for v in data]
        h = states(base, hist, p, mode)[:, -1]
        torch.nn.functional.cross_entropy(logits(h, sign, prior, p), y[i]).backward()
        torch.nn.utils.clip_grad_norm_(p, 1.0)
        opt.step()
    return [v.detach() for v in p]


def pack(data, coef):
    hist, query, sign = data
    return vec(hist), vec(sign), vec(s.c.norm(query @ coef["query"]))


def fit(rng, seed, modes=MODES):
    m = r.train(rng)
    b, z = s.batch(rng, 1024)
    data = s.inputs(m, b)
    y = z.change @ r.KEY
    coeff = s.fit(data, y)
    net, _, _, batches, main = f.core.foundation(seed, rng)
    base = f.backbone(net)
    init = [
        vec(rng.normal(0, 0.09, size=shape))
        for shape in [(8, 8), (18, 8), (8, 8), (18, 8), (24, 4)]
    ]
    ix = 4 * batches + torch.tensor(rng.integers(4, size=tuple(batches.shape)))
    bank = {
        k: learn(base, pack(data, coeff), torch.tensor(y), init, ix, k) for k in modes
    }
    if "direct" in bank:
        bank["output"] = bank["direct"]
    return (m, coeff, base, bank), f.core.check(net, main)


def priors(system, b):
    m, coeff, base, bank = system
    hist, sign, ref = pack(s.inputs(m, b), coeff)
    out = s.predict(m, b, coeff)
    for mode, p in bank.items():
        path = states(base, hist, p, mode)
        h = path[:, -1]
        log = logits(h, sign, ref, p)
        out[mode] = torch.softmax(log, 1).numpy()
        if mode in WRITE:
            ext = states(base, hist, p, mode, True)
            assert torch.equal(ext, path)
            direct = logits(ext[:, -1], sign, ref, p)
            assert torch.equal(log, direct)
            out[mode + "_expanded"] = torch.softmax(direct, 1).numpy()
            for key, v in {"neg": -h, "swap": h.roll(4, 0)}.items():
                out[mode + "_" + key] = torch.softmax(
                    logits(v, sign, ref, p), 1
                ).numpy()
            out[mode + "_off"] = out["query"]
    if "output" in out:
        assert np.allclose(out["direct"], out["output"], atol=1.0e-10, rtol=1.0e-10)
    return out


def test(system, rng, mode):
    b, z = s.batch(rng, 128, mode)
    scores = s.evaluate(system[0], b, z, priors(system, b))
    for group in scores.values():
        for k in WRITE:
            assert group[k] == group[k + "_expanded"]
    return scores


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = fit(rng, seed)
    return {"general": gen, "env": [test(system, rng, i) for i in range(5)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
