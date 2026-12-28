"""Separate within-environment swaps from a blind exchange of entire device memories."""

import json

import numpy as np
import rtm_repair_memodaydory_nutmegprion as n
import torch

g, s, r, c = n.g, n.s, n.r, n.c
SEEDS = range(71101001, 71101004)
ARMS = ("early", "linear", "tanh", "joint")


def swaps(rng, size):
    ids = np.arange(4 * size)
    within = np.roll(ids.reshape(4, size), 1, axis=1).ravel()
    order = rng.permutation(len(ids))
    mixed = np.empty_like(order)
    mixed[order] = np.roll(order, 1)

    def expand(v):
        assert np.all(ids != v) and np.array_equal(np.sort(v), ids)
        return (v[:, None] * 4 + np.arange(4)).ravel()

    return expand(within), expand(mixed)


def variants(x, i, j):
    return {
        "real": x,
        "within": x[i],
        "mixed": x[j],
        "ownonly": np.column_stack((x[j, :2], x[:, 2:])),
        "peersonly": np.column_stack((x[:, :2], x[j, 2:])),
    }


def compute(model, x, prior, h, v):
    system, base, bank = model
    p = dict(prior)
    for mode in (*n.MODES, "output"):
        t = n.coefficient(base, n.pack((x, h, v))[0], bank[mode], mode).numpy()
        p[mode] = c.norm(h + t * v)
        if mode in n.WRITE:
            p[mode + "_zero"] = c.norm(h)
            p[mode + "_negative"] = c.norm(h - t * v)
            p[mode + "_positive"] = c.norm(h + t.clip(min=0) * v)
    assert np.allclose(p["joint"], g.estimates((x, h, v), system[-1])[0]["joint"])
    return p


def trial(seed):
    rng = np.random.default_rng(seed)
    model, score = n.fit(rng, seed)
    system, base, bank = model
    rows = [s.batch(rng, 128, i) for i in range(4)]
    packet = [g.prepare(system, b) for b, _ in rows]
    x = np.concatenate([item[0][0] for item in packet])
    i, j = swaps(rng, 128)
    v = variants(x, i, j)
    plans = []
    for env, ((b, _), ((q, h, delta), prior, _)) in enumerate(
        zip(rows, packet, strict=True)
    ):
        m = slice(env * 512, (env + 1) * 512)
        p = compute(model, q, prior, h, delta)
        for tag, feature in v.items():
            if tag == "real":
                continue
            feat = feature[m]
            z = n.pack((feat, h, delta))[0]
            for mode in ARMS:
                if mode == "joint":
                    p[mode + "_" + tag] = g.estimates((feat, h, delta), system[-1])[0][
                        "joint"
                    ]
                else:
                    t = n.coefficient(base, z, bank[mode], mode).numpy()
                    p[mode + "_" + tag] = c.norm(h + t * delta)
        plans.append(r.plan(system[0], b.query, p))
    results = []
    for (b, device), (actions, l) in zip(rows, plans, strict=True):
        o = b.query
        result = {}
        for k, a in (("own", None), ("fixed", actions["old"][0])):
            outputs = r.execute(o, device, actions, l, a)
            result[k] = r.grade(o, device, outputs, base="early")
        results.append(result)
    return {
        "env": results,
        "general": score,
        "same_env": int(np.sum(j[::4] // 512 == np.arange(512) // 128)),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
