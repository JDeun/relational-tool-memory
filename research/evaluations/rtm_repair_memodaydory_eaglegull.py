"""Replay a delayed sensor correction without retroactively taking another action."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_fawnfinch as f
import torch

c, h, g = f.c, f.h, f.g
SEEDS = range(66401001, 66401003)


class State(NamedTuple):
    used: int
    chosen: int
    estimate: bytes
    inputs: bytes
    before: tuple
    after: tuple


def read(model, o, recorded, prior=None, edited=None):
    if prior is not None and edited >= prior.used:
        return prior
    system, base, bank = model
    w = bank["split"]
    k, j = h.read(system, o, "corrected")
    a, y = recorded
    p = j[np.arange(1), a, y]
    p = p / p.sum(1, keepdims=True)

    def decode(prob, obs):
        pack = f.features(o, k, prob, obs)
        r = f.recurrent(pack[0], w)
        state = f.hidden(base, pack, w, "split")
        logits = state @ w[5] + w[6]
        guess = int(c.decide(torch.softmax(logits, 1).numpy())[0, 2])
        return (*(v.numpy().tobytes() for v in (*pack, r, state, logits)), guess)

    return State(
        int(k[0]),
        int(c.route(j)[0]),
        j.tobytes(),
        o.events[:, : k[0]].tobytes(),
        decode(j.sum(2).mean(1), None),
        decode(p, recorded),
    )


def single(model, rng, e, index):
    o, z = g.panel(rng, e, 1)
    copy = o.events.copy()
    copy[0, index, 2] ^= 1
    bad = o._replace(events=copy)
    _, joint = h.read(model[0], bad, "corrected")
    a, y, _ = c.act(bad, z, joint)
    fixed = a, y
    start = read(model, bad, fixed)
    assert start.chosen == a[0]
    now = read(model, o, fixed, start, index)
    assert now == read(model, o, fixed)
    undo = read(model, bad, fixed, now, index)
    assert undo == start
    assert read(model, o, fixed, undo, index) == now
    if index >= start.used:
        assert now is start
    key = int((g.target(o, z) @ np.array([2, 1]))[0])
    out = [
        index < start.used,
        now.used > start.used,
        now.used < start.used,
        start.chosen != now.chosen,
    ]
    for l, r in ((start.before, now.before), (start.after, now.after)):
        out.extend(
            [
                l[-2] != r[-2],
                l[-1] != r[-1],
                l[-1] != key and r[-1] == key,
                l[-1] == key and r[-1] != key,
            ]
        )
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    model, general = f.fit(rng, seed, ("split",))

    def group(e, fixed):
        return np.sum(
            [
                single(model, rng, e, 0 if fixed else int(rng.integers(8)))
                for _ in range(16)
            ],
            0,
        ).tolist()

    return {
        "general": general,
        "env": [[group(e, True), group(e, False)] for e in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
