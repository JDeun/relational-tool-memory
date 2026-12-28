"""Recompute from fixed event keys. Never relabel an action using a revised policy."""

import json

import numpy as np
import rtm_repair_memodaydory_riverwarbler as r
import torch
from rtm_repair_memodaydory_riverwarbler import d, f, h, o, vec

SEEDS = range(54401001, 54401003)
EDITS = tuple((0, 0, k) for k in range(4)) + tuple((k, 0, 0) for k in range(1, 5))


def evidence(events, edits):
    records = {}
    for key, value in events:
        if key in records and value != records[key]:
            raise ValueError("conflicting copies")
        records[key] = value
    if not set(edits) <= set(records):
        raise ValueError("missing observation")
    cells = np.array([edits.get(k, records[k]) for k in sorted(records)], int)
    return cells.reshape(-1, 2, 4)


def asbytes(z):
    if torch.is_tensor(z):
        z = z.detach().numpy()
    return np.ascontiguousarray(z).tobytes()


def snapshot(bundle, scale, old, now, ids):
    net, cache, models = bundle
    x, parts = r.prepare(old, now)
    v = vec((x - scale[0]) / scale[1])
    cases = {}
    for j, mode in enumerate(("early", "middle")):
        w, read, _, bias = models[mode]
        offset = v @ w
        z = cache[j]
        z = torch.cat((z[:, :-1], z[:, -1:] + offset[:, None]), 1)
        after = net.layer(z, j + 1)
        out = net.layer(after, 2) if j == 0 else after
        logits = out[:, -1] @ read + bias
        assert torch.equal(
            logits, d.forward(mode, net, cache, torch.arange(16), v, models[mode])
        )
        law = r.combine(parts, logits.softmax(1).numpy())
        single, joint = o.action(law[0])
        plan = f.allocate(f.gains(law)[1], ids)
        cases[mode] = tuple(
            map(
                asbytes,
                (x, offset, after, logits, single[ids], joint[ids], plan[0], plan[1]),
            )
        )
    return cases


def one(rng, bundle, scale, i):
    old, now, active = h.data(rng, 16, i)
    ids = f.draw(rng, o.tables([(1.0, *active)]), 1)
    events = [(k, int(now[k])) for k in np.ndindex(now.shape)]
    dup = events + events[::3] * 2
    rng.shuffle(dup)
    before = snapshot(bundle, scale, old, now, ids)
    # Freeze what was announced and selected at this point, even if a new plan differs.
    ledger = tuple((m, *q[4:]) for m, q in before.items())
    assert before == snapshot(bundle, scale, old, evidence(dup, {}), ids)
    counts = {m: np.zeros(8, int) for m in before}
    for key in EDITS:
        edit = {key: 1 - int(now[key])}
        new = snapshot(bundle, scale, old, evidence(dup, edit), ids)
        corrected = now.copy()
        corrected[key] ^= 1
        assert new == snapshot(bundle, scale, old, corrected, ids)
        withdrawn = snapshot(bundle, scale, old, evidence(dup, {}), ids)
        again = snapshot(bundle, scale, old, evidence(events, edit), ids)
        assert withdrawn == before and again == new
        assert ledger == tuple((m, *q[4:]) for m, q in before.items())
        for m, row in counts.items():
            row += [x != y for x, y in zip(before[m], new[m], strict=True)]
    return {m: a.tolist() for m, a in counts.items()}


def trial(seed):
    rng = np.random.default_rng(seed)
    data, scale = r.dataset(rng)
    bundle, gen = r.setup(seed, rng, data)
    return {
        "seed": seed,
        "general": gen,
        "edits": len(EDITS),
        "env": [one(rng, bundle, scale, i) for i in range(4)],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
