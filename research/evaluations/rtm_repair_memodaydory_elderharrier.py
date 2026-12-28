"""Use only realized training outcomes to decide when past writes should weaken."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnoriole as a
import torch

b, w, z = a.b, a.w, a.z
SEEDS = range(95901001, 95901005)
GRID = np.array([1.0, 0.0, 0.25, 0.5, 0.75, 1.25])


def level(r):
    return int(r.abs().mean() >= 0.30)


def scale(r, x):
    return (r * x).clamp(-0.98, 0.98)


def budget(n):
    assert n in (32, 64)
    return 1536 // n, 4096 // n


def fit(system, rng, n):
    base, _head, D, net, rho, k, _ = system
    past, next_n = budget(n)
    loss = np.zeros((2, len(GRID)))
    counts = np.zeros((2, len(GRID)), dtype=int)
    for _ in range(n):
        wires = z.links(rng)
        u, m = z.PATHS[int(rng.integers(len(z.PATHS)))]
        cut = int(rng.integers(9, 40)) * past // 48
        old, g = z.draw(rng, past, wires, np.where(np.arange(past) < cut, u, m))
        pre = z.start(rng, old)
        _, r = z.memory(net, k, rho, g, z.execute(old, pre, pre.j))
        v, obs, event = z.future(rng, wires, m, next_n)
        x, _, cue = z.cues(rng, base, D, obs)
        gain = z.gain(z.unit_response(w.capture(base, x)))
        tables = [b.probs((cue * gain * scale(r, t)).numpy()) for t in GRID]
        key = level(r)
        pick = loss[key].argmin()
        counts[key, pick] += 1
        act = b.actions(net, event, v, tables[pick])
        record = z.execute(v, event, act)
        truth = b.c.query(v, v.task)[0].prod(-1)
        post = b.e.posterior(net, record)[1]
        for j, tab in enumerate(tables):
            value = b.d.norm(post * tab[:, b.d.U]) @ net.target[b.e.FLIP]
            sign = b.c.take(value, v.task)
            loss[key, j] -= np.log((1 + sign * truth) / 2).sum()
    assert np.isfinite(loss).all()
    return {"strength": GRID[loss.argmin(-1)].tolist(), "counts": counts.tolist()}


def assess(system, rng, u, m, trained):
    net, v, obs, event, weights, r, x, y, cue, p = a.inputs(system, rng, u, m)
    base, head = system[:2]
    tables = z.reference(weights, obs, cue, r, system[5])
    normal = w.tail(p, p.normal)[0]
    j = z.unit_response(p)
    plain = p.full[:, -1] @ head
    errors = []
    general = {}
    key = level(r)
    for name, mult in (
        ("short", trained["short"]["strength"][key]),
        ("long", trained["long"]["strength"][key]),
        ("fixed", 1.0),
    ):
        write = scale(r, mult)
        state = w.write(p, write)
        tail = w.tail(p, state)[0]
        logits = w.patch(base, x, p, state, tail)[:, -1] @ head
        general[name] = [
            int((logits.sign() != plain.sign()).sum()),
            int((logits.sign() == y).sum()),
            int((plain.sign() == y).sum()),
        ]
        value = z.evidence(tail, normal, cue[..., None] * p.q[:, 3], j)
        expanded = z.gain(j) * cue * write
        errors.append(float((value - expanded).abs().max()))
        tables[name] = b.probs(value.numpy())
        tables[name + "_external"] = b.probs(expanded.numpy())
        tables[name + "_multiply"] = b.probs((cue * write).numpy())
    assert max(errors) < 1.0e-10
    acts, _logs, out = z.decisions(net, v, event, tables)
    for name in general:
        ext = name + "_external"
        assert np.array_equal(acts[name], acts[ext])
        assert np.array_equal(
            b.c.take(out[name], v.task) >= 0, b.c.take(out[ext], v.task) >= 0
        )
    return {
        "scores": z.h.grade(v, out, "adapter"),
        "error": max(errors),
        "general": general,
        "level": key,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    rows = []
    training = []
    with torch.no_grad():
        for seed in seeds:
            rng = np.random.default_rng(seed)
            with torch.enable_grad():
                system = z.setup(seed, rng)
            learned = {
                k: fit(system, np.random.default_rng(seed + n * 1000), n)
                for k, n in (("short", 64), ("long", 32))
            }
            rows.append([assess(system, rng, u, m, learned) for u, m in z.PATHS])
            training.append(learned)
    result = z.h.report(rows, seeds, "short", z.N)
    return dict(**result, training=training)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
