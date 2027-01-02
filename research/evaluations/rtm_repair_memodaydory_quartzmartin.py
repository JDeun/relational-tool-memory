"""Propagation and reversal of confirmed corrections across two memory channels."""

import json

import numpy as np
import rtm_repair_memodaydory_bronzekite as tree
import rtm_repair_memodaydory_peachrail as h
import torch

SEEDS = range(64801001, 64801003)


def snapshot(system, t, target, seq):
    base, params = system
    p = params["split"]
    prior, top, family, _ = t.read()
    x = h.features((seq[None],), prior[target : target + 1])
    z = h.state(base, x, p, "split")
    logits = z @ p[2] + p[3]
    pred = h.g.f.decide(torch.softmax(logits, 1).numpy())[0, 2]
    return (
        t.h.tobytes(),
        t.log.tobytes(),
        t.full.tobytes(),
        seq.tobytes(),
        *(a.numpy().tobytes() for a in (*x, z, logits)),
        top,
        family,
        int(pred),
    )


def trial(system, hist, t, seq, y, edit):
    bank = tree.Tree(hist)
    v = seq.copy()

    def state():
        return snapshot(system, bank, t, v)

    def toggle(d):
        if edit[0] == "event":
            v[edit[1]] ^= 1
        else:
            _, u, a = edit
            bank.edit(u, a ^ d, a ^ (1 - d))

    pristine = state()
    toggle(0)
    bad = state()
    assert bad == snapshot(system, tree.Tree(bank.h.copy()), t, v.copy())
    toggle(1)
    good = state()
    assert good == pristine
    toggle(0)
    assert state() == bad
    toggle(1)
    assert state() == pristine
    assert (bad[4] == good[4]) == (edit[0] != "event")
    if edit[0] == "event":
        assert bad[5] == good[5]
    return [int(bad[j] != good[j]) for j in (8, 9, 5, 6, 7, 10)] + [
        int(bad[-1] != y and good[-1] == y),
        int(bad[-1] == y and good[-1] != y),
    ]


def evaluate(rng, system, e, b=32):
    result = []
    for _ in range(b):
        data, key = h.g.draw_panel(rng, e, 1, shots=int(rng.integers(1, 4)))
        (hist,), (target,), (k,), (seq,) = data
        i, j = divmod(int(rng.choice(hist.size, p=hist.ravel() / 24)), 4)
        result.append(
            [
                trial(system, hist, target, seq, key[1][0], edit)
                for edit in (("past", i, j), ("event", int(rng.integers(k))))
            ]
        )
    return np.sum(result, axis=0).tolist()


def run(seed):
    rng = np.random.default_rng(seed)
    system, general = h.fit(rng, seed, modes=("split",))
    return {"general": general, "env": [evaluate(rng, system, e) for e in range(4)]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [run(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
