"""One latent law per group, integrating earlier signals without looking ahead."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_silverpetronia as t
import torch

b, z, g, c, h = t.b, t.z, t.g, t.c, t.h
batch, history, channel = t.batch, t.history, t.channel
N = t.N
SEEDS = range(98901001, 98901005)
ARMS = (
    "group",
    "external",
    "raw",
    "sign",
    "adapter",
    "early",
    "never",
    "temporary",
    "output",
    "remove",
    "reverse",
)


def pooled(w, rows, anchor, hazard=0.25):
    initial = (1 - hazard) * w + hazard * anchor
    # Scale each likelihood by a common factor, then include prefixes up to i-1.
    products = np.cumprod(rows / rows.max(1, keepdims=True), axis=0)
    all_states = np.vstack((initial, initial * products))
    return t.stream.unit(all_states)


def priors(name, w, p, first, anchor):
    if name == "early":
        return t.priors(name, w, p, first, anchor)
    return pooled(w, first, anchor, 0 if name == "never" else 0.25)[:-1]


def settle(name, w, joint, anchor):
    if name in ("early", "temporary"):
        return g.update(w, joint, anchor)
    return pooled(w, joint, anchor, 0 if name == "never" else 0.25)[-1].copy()


def block(system, tokens, st, p, anchor, arms=ARMS, prior_fn=priors, primary="group"):
    v, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = b.e.likelihood(net, kernel, event, obs)
    out, act, errors = {}, {}, []
    for name in arms:
        weights = prior_fn(name, st[name], p, first, anchor)
        tab, err = channel(system, tokens, weights, name)
        errors.append(err)
        j = event.j if name == "output" else b.actions(net, event, v, tab)
        record = z.execute(v, event, j)
        out[name] = b.decode(net, record, tab)
        act[name] = j
        if name not in ("remove", "past"):
            joint = b.e.likelihood(net, kernel, record, obs)
            st[name] = settle(name, st[name], joint, anchor)
    assert np.array_equal(st[primary], st["external"])
    row = g.o.compare(v, out, act, primary)
    truth, side, seen = c.query(v, v.task)

    def good(vv):
        ok = (c.infer(c.take(vv, v.task), side, seen) == truth).all(-1)
        return ok.reshape(4, 4, 4).sum((1, 2)).tolist()

    row.update(parts={k: good(val) for k, val in out.items()}, error=max(errors))
    return row


def assess(system, rng, u, shift, arms=ARMS, prior_fn=priors, primary="group"):
    net, _, k, wires = system[3:]
    old, g0 = history(rng, wires, u)
    p = b.s.trust(net, k, old, g0)
    anchor = g.reset(p)
    st = dict.fromkeys(arms, p)
    stable, duration = rng.integers(1, 4, 2).tolist()

    def step(state, tokens):
        return block(system, tokens, state, p, anchor, arms, prior_fn, primary)

    prefix = [
        step(st, batch(system, rng, mode)) for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for _ in range(2):
        other = copy.deepcopy(rng)
        after = batch(system, rng, u)
        stay = batch(system, other, shift)
        assert np.array_equal(after[2].y, stay[2].y) and np.array_equal(
            after[0].task, stay[0].task
        )
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    result = g.o.total(groups[:2])
    result.update(
        phases=[prefix[0], prefix[stable], *groups], timing=[stable, duration]
    )
    return result


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([t.trial(seed, assess) for seed in seeds], seeds, "group", 2 * N)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
