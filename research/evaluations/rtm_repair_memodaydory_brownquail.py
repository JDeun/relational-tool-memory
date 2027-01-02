"""Replay a correction on a single evidence event, with a frozen learner."""

import json
from dataclasses import dataclass

import numpy as np
import rtm_repair_memodaydory_driftlark as d
import torch

SEEDS = range(56201001, 56201003)
h = d.h


@dataclass(frozen=True)
class Edit:
    event: int
    revision: int
    previous: int
    new: int


def replay(original, log):
    n, t, scan, a, y = original
    updated = y.copy()
    for i, e in enumerate(log, 1):
        if (
            e.event != scan[0]
            or e.revision != i
            or e.previous != updated[0]
            or e.new != 1 - e.previous
        ):
            raise ValueError("unknown event or revision")
        updated[0] = e.new
    return n, t, scan, a, updated


def versions(data):
    *features, y = data
    event = int(features[2][0])
    old = y.copy()
    old[0] ^= 1
    log = []
    for i in range(4):
        current = replay((*features, old), log)
        yield current
        prev = int(current[-1][0])
        log.append(Edit(event, i + 1, prev, 1 - prev))


def snapshot(sys, packets):
    (net, models, scale) = sys
    inputs, arms = zip(*packets, strict=True)
    bundle, _ = d.prep(net, inputs, scale)
    cache, x, base, joint = bundle
    post = {"reset": np.stack([v["reset"] for v in arms])}
    layers = {}
    for j, k in enumerate(("early", "middle")):
        w, r, _, bias = models[k]
        write = x @ w
        z = cache[j]
        state = torch.cat([z[:, :-1], z[:, -1:] + write[:, None]], 1)
        for i in range(j + 1, 3):
            state = net.layer(state, i)
        logits = state[:, -1] @ r + bias
        law = torch.softmax(base + 2 * torch.tanh(0.5 * logits), 1)
        assert torch.equal(
            law, d.weight(net, bundle, torch.arange(len(inputs)), k, models[k])
        )
        layers[k] = (write.numpy(), state.numpy(), law.numpy())
        post[k] = np.einsum("ni,niajk->najk", law.numpy(), joint)
    out = {}
    for k, batch in post.items():
        single, pair = h.decisions(batch[:, 0].sum(1))
        one, both = h.decisions(batch[:, 0])
        plans = np.stack([h.plan(z) for z in batch])
        out[k] = dict(
            zip(("write", "hidden", "law"), layers.get(k, ()), strict=k in layers)
        )
        out[k].update(
            joint=batch, single=single, pair=pair, one=one, both=both, plan=plans
        )
    return out


def delta(states, labels):
    out = {}
    for k in states[0]:
        old, new, undo, redo = [s[k] for s in states]
        change = {}
        for field, a in old.items():
            b = new[field]
            assert a.tobytes() == undo[field].tobytes()
            assert b.tobytes() == redo[field].tobytes()
            change[field] = int((a != b).reshape(len(a), -1).any(1).sum())
        before = old["pair"] == labels
        after = new["pair"] == labels
        change.update(
            fixed=int((~before & after).sum()),
            lost=int((before & ~after).sum()),
            restored=len(before),
        )
        out[k] = change
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    sys, gen = d.fit(seed, rng)

    def test(env, shift):
        past = d.m.support(rng, d.m.oldlaw(env, shift))
        samples = [h.scene(rng, env) for _ in range(8)]
        groups = []
        for data, _ in samples:
            items = list(versions(data))
            assert np.array_equal(items[1][-1], data[-1])
            groups.append([d.pack(q, past) for q in items])
        states = [snapshot(sys, group) for group in zip(*groups, strict=True)]
        return delta(states, np.array([key[0] for _, key in samples]))

    return {
        "seed": seed,
        "general": gen,
        "env": [test(e, k) for e in h.TEST for k in (0, 1)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
