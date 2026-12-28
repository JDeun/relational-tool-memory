"""Learn post-experiment predictions, leaving action outcomes outside the input."""

import json

import numpy as np
import rtm_repair_memodaydory_peakgull as k
import torch
from rtm_repair_memodaydory_peakgull import MODES, STEPS, b, c, s, setup, vec

SEEDS = range(58401001, 58401003)


def loss(prob, z, actual, tags):
    # Probabilities of all paired outcomes conditional on each factual training audit.
    total = torch.einsum("bi,biajk->bajk", prob, z)
    seen = total[torch.arange(len(tags))[:, None], torch.arange(6)[None, :], actual]
    dist = seen / seen.sum(2, keepdim=True)
    table = torch.arange(4)[None, :]
    same = table == tags[:, None]
    first = (table // 2) == (tags[:, None] // 2)
    second = (table % 2) == (tags[:, None] % 2)

    def logp(mask):
        return (dist * mask[:, None]).sum(2).clamp_min(1.0e-15).log().mean()

    return -0.5 * logp(same) - 0.25 * (logp(first) + logp(second))


def train(net, pack, target, batches, mode, init):
    params = [p.clone().requires_grad_() for p in init]
    opt = torch.optim.Adam(params, lr=0.007)
    z, actual, tags = target
    for idx in batches:
        opt.zero_grad(set_to_none=True)
        p = k.weights(net, pack, idx, mode, params)
        obj = loss(p, z[idx], actual[idx], tags[idx])
        obj.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return [p.detach() for p in params]


def fit(seed, rng, count=768, steps=128):
    gen = torch.Generator().manual_seed(seed + 6000)
    ids = torch.randint(2048, (STEPS, 64), generator=gen)
    net, head, _, _ = setup(seed, ids, c.general(rng, 2048))
    q, y = c.general(rng, 1024)
    before = b.forward(net, q) @ head
    data, meta = zip(*k.trainset(rng, count), strict=True)
    pack, scale = k.prep(net, data)
    labels = torch.tensor([key[0] for _, key in meta])
    actual = torch.tensor(np.stack([key[1] for _, key in meta]), dtype=torch.long)
    target = vec(pack[-1]), actual, labels
    dim = pack[2].shape[-1]
    init = [
        0.04 * torch.randn(shape, dtype=q.dtype, generator=gen)
        for shape in ((pack[1].shape[-1], 8), (dim, 8), (8, 9), (dim, 9), (9,))
    ]
    batches = torch.randint(count, (steps, 64), generator=gen)
    systems = {name: train(net, pack, target, batches, name, init) for name in MODES}
    assert torch.equal(before, b.forward(net, q) @ head)
    return (net, systems, scale), int((before.sign() == y).sum())


def predictions(system, data):
    net, systems, scale = system
    out = k.predictions(system, data)
    pack, _ = k.prep(net, data, scale)
    idx = torch.arange(len(data))
    for mode in ("early", "middle"):
        w, u, *rest = systems[mode]
        for name, v, r in (("_local", w, 0 * u), ("_query", 0 * w, u)):
            p = k.weights(net, pack, idx, mode, [v, r, *rest]).numpy()
            z = np.einsum("ni,niajk->najk", p, pack[-1])
            out[mode + name] = z / z[:, 0].sum((1, 2))[:, None, None, None]
    return out


def evaluate(system, samples):
    data, meta = zip(*samples, strict=True)
    prob = predictions(system, data)
    return s.h.average(
        [
            s.evaluate({**arms, **{name: z[j] for name, z in prob.items()}}, key)
            for j, (arms, key) in enumerate(meta)
        ]
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = fit(seed, rng)
    return {
        "seed": seed,
        "general": gen,
        "env": [
            evaluate(system, [k.sample(rng, e, True) for _ in range(128)])
            for e in s.TEST
        ],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
