"""The recurrent write itself decides whether two more innovations run."""

import json

import numpy as np
import rtm_repair_memodaydory_dawnoriole as a
import torch

b, w, z = a.b, a.w, a.z
SEEDS = range(95701001, 95701005)


def mask(score, mode):
    stop = (score.abs() >= 0.35).all(-1)
    if mode == "always":
        return torch.ones_like(stop)
    if mode == "never":
        return torch.zeros_like(stop)
    assert mode == "adaptive"
    return stop


def route(p, initial, cue, mode):
    state = initial * p.decay[:, 3, :, None, None]
    ref = p.normal * p.decay[:, 3, :, None, None]
    g = p.beta[:, 2, 2]
    amp = (w.EPS * g * (1 - g))[..., None] * p.innovation
    direction = p.k[:, 2, 2] * p.decay[:, 3, :, None]
    idx = torch.arange(len(initial))
    query = cue[..., None] * p.q[:, 3]

    def evidence():
        j = w.read(w.outer(direction, amp), p.q[:, 3])
        return z.evidence(state, ref, query, j), j

    counts = []
    for j in range(3):
        counts.append(len(idx))
        key = p.k[idx, 3, j]
        beta = p.beta[idx, 3, j, :, None]
        v = p.v[idx, 3, j]
        state[idx] += w.outer(key, beta * (v - w.project(state[idx], key)))
        ref[idx] += w.outer(key, beta * (v - w.project(ref[idx], key)))
        direction[idx] -= key * (beta * (direction[idx] * key).sum(-1, keepdim=True))
        if j == 0:
            interim, first = evidence()
            early = mask(interim, mode)
            idx = torch.where(~early)[0]
    final, unit = evidence()
    return state, final, early, first, unit, counts


def assess(system, rng, u, m):
    net, v, obs, event, weights, r, x, y, cue, p = a.inputs(system, rng, u, m)
    base, head = system[:2]
    tables = z.reference(weights, obs, cue, r, system[5])
    state = w.write(p, r)
    plain = p.full[:, -1] @ head

    def replay(source, mode):
        last, value, stop, first, unit, counts = route(p, source, cue, mode)
        logits = w.patch(base, x, p, source, last)[:, -1] @ head
        return last, value, stop, first, unit, counts, logits

    modes = {}
    general = {}
    for name, source, mode in (
        ("adaptive", state, "adaptive"),
        ("short", state, "always"),
        ("long", state, "never"),
        ("off", p.normal, "adaptive"),
        ("restore", state.clone(), "adaptive"),
    ):
        last, value, stop, first, unit, counts, logits = replay(source, mode)
        assert counts == [len(x)] + [int((~stop).sum())] * 2
        tables[name] = b.probs(value.numpy())
        general[name] = [
            int((logits.sign() == y).sum()),
            int((logits.sign() != plain.sign()).sum()),
            *counts,
        ]
        modes[name] = (last, value, stop, first, unit, logits)
    for a0, b0 in zip(modes["adaptive"], modes["restore"], strict=True):
        assert torch.equal(a0, b0)
    assert torch.allclose(modes["off"][-1], plain, rtol=0, atol=1.0e-10)
    assert not modes["off"][2].any()
    assert torch.equal(modes["long"][0], w.tail(p, state)[0])
    _, val, stop, J, _, _ = modes["adaptive"]
    direct_stop = mask(z.gain(J) * cue * r, "adaptive")
    assert torch.equal(stop, direct_stop)
    final_unit = torch.where(direct_stop[:, None, None], J, z.unit_response(p))
    expanded = z.gain(final_unit) * cue * r
    err = float((expanded - val).abs().max())
    assert err < 1e-10
    tables["expanded"] = b.probs(expanded.numpy())
    acts, _logs, out = z.decisions(net, v, event, tables)

    def flips(q):
        return int(
            (
                (b.c.take(out[q], v.task) >= 0)
                != (b.c.take(out["adaptive"], v.task) >= 0)
            ).sum()
        )

    diff = {
        k: [int((act != acts["adaptive"]).sum()), flips(k)] for k, act in acts.items()
    }
    assert diff["expanded"] == diff["restore"] == [0, 0]
    assert np.array_equal(acts["off"], acts["remove"]) and np.array_equal(
        out["off"], out["remove"]
    )
    return {
        "scores": z.h.grade(v, out, "adapter"),
        "error": err,
        "general": general,
        "diff": diff,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return z.h.report([z.trial(seed, assess) for seed in seeds], seeds, "adaptive", z.N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
