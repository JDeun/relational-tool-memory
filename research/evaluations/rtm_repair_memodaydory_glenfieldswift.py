"""Learn on separate source services and freeze all answer weights before transfer."""

import json

import numpy as np
import rtm_repair_memodaydory_dunecloudjay as e
import torch
from rtm_repair_memodaydory_dunecloudjay import a, b, j, u

SEEDS = range(271101001, 271101009)


def origin(params, flag):
    state = j.prepare(params, flag)[1]
    active = np.flatnonzero(state.reshape(10, -1).sum(1))
    assert active.size == 1
    return int(active[0])


def develop(first, n=8):
    raw = []
    observed = []
    inventory = set()
    for seed in range(first, first + n):
        params, _, applied, samples = e.teach(seed)
        raw.extend(samples)
        observed.append(applied)
        inventory.update(origin(params, k) for k in range(2))
    data = tuple(torch.cat(xs, dim=0) for xs in zip(*observed, strict=True))
    assert len(raw) == data[2].numel() == n * 384
    init = b.narrow(u.start(first))
    return e.train(raw, data, init), inventory


def batch(seed, idx, weights):
    params = j.h.fit(seed)
    records = [
        e.trial(seed, k, u.KINDS[(idx + k) % 4], params, weights) for k in range(8)
    ]
    return records, [origin(params, k % 2) for k in range(8)]


def snapshot(weights):
    return tuple(w.numpy().tobytes() for model in weights for w in model)


def study(seeds):
    dev = seeds[0] + 30000
    assert set(seeds).isdisjoint(range(dev, dev + 8))
    weights, inventory = develop(dev)
    before = snapshot(weights)
    completed = [batch(s, idx, weights) for idx, s in enumerate(seeds)]
    assert before == snapshot(weights)
    for records, slots in completed:
        for row, slot in zip(records, slots, strict=True):
            row["seen"] = slot in inventory
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "development_groups": len(inventory),
        "batches": [v[0] for v in completed],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
