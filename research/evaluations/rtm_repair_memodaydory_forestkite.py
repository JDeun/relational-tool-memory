"""Event-sourced correction and withdrawal. No target labels enter the revision."""

import json

import numpy as np
import rtm_repair_memodaydory_velvetgull as v
import torch

g = v.g
d = g.d
SEEDS = range(60201001, 60201003)


def replay(system, data, audit=None):
    net, params, _ = system
    if audit is not None:
        ix, changed = audit
        data = [
            (g.f.edit(fields, int(j) if flag else 0), tags)
            for (fields, tags), j, flag in zip(data, ix, changed, strict=True)
        ]
    pack = v.prepare(net, data)
    out, w = v.state(net, pack, torch.arange(len(data)), "middle", params["middle"])
    raw = pack[-1].numpy() * w.numpy()[:, :, None]
    if audit is not None:
        keep = np.where(
            changed[:, None], np.arange(9) == 0, np.arange(9) != ix[:, None]
        )
        raw = raw * keep[:, :, None]
    p = d.norm(raw)
    return out.numpy(), w.numpy(), p, *d.decide(p.sum(1))


def identical(a, b):
    return np.logical_and.reduce(
        [
            np.all(
                x.copy(order="C").view(np.uint8).reshape(len(x), -1)
                == y.copy(order="C").view(np.uint8).reshape(len(y), -1),
                1,
            )
            for x, y in zip(a, b, strict=True)
        ]
    )


def count(p, q, changed, label):
    old = d.decide(p.sum(1))
    diff = d.decide(q.sum(1))[1] != old[1]
    return np.r_[
        changed.sum(),
        diff.sum(),
        (diff & changed).sum(),
        d.grade(p, old, label).sum(0)[:2],
        d.grade(q, old, label).sum(0),
    ].tolist()


def verify(system, data, meta):
    before = replay(system, data)
    p = before[2]
    event_id = 0
    used = np.zeros((len(p), 8), bool)
    ix = d.next_index(p, "find", used)
    loc, label = map(np.stack, zip(*meta, strict=True))
    truth = (ix, ix == loc)

    # Events with an already registered source never add a new measurement.
    def rebuild(log):
        seen = {event_id}
        current = None
        for identity, result in log:
            if identity not in seen:
                seen.add(identity)
                current = result
        return replay(system, data, current)

    event = (1, truth)
    revised = rebuild([event])
    undo = rebuild([])
    redo = rebuild([event])
    duplicate = rebuild([(event_id, (ix, np.zeros(len(p), bool)))])
    restored = (
        identical(before, undo)
        & identical(revised, redo)
        & identical(before, duplicate)
    )
    assert restored.all()
    changed = truth[1]
    delta = ~identical(before[:1], revised[:1])
    assert not (delta & ~changed).any()
    q = revised[2]
    old_conditional = d.update(p, *truth)
    error = np.max(np.abs(old_conditional.sum(1) - q.sum(1)))
    assert error < 1.0e-12
    counts = {"middle": count(p, q, changed, label)}
    for name, base in g.fixed(data, g.raw(data), system[-1]).items():
        j = d.next_index(base, "find", used)
        counts[name] = count(base, d.update(base, j, j == loc), j == loc, label)
    return {
        "counts": counts,
        "error": float(error),
        "restored": int(restored.sum()),
        "delta": int(delta.sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system, gen = v.fit(seed, rng, True, modes=("middle",))

    def evaluate(e):
        data, meta = zip(*(g.generate(rng, e) for _ in range(64)), strict=True)
        return verify(system, data, meta)

    return {"seed": seed, "general": gen, "env": [evaluate(e) for e in g.ENV]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(i) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
