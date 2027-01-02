"""Matched device trajectories with delayed, hidden and reversible shifts."""

import json

import numpy as np
import rtm_repair_memodaydory_azurewarbler as f
import torch

o, b, z, h, a, l = f.o, f.b, f.z, f.h, f.a, f.l
SEEDS = range(97501001, 97501005)
PATHS = ("000000", "111111", "001111", "001100")
ARMS = (
    "returning",
    "external",
    "raw",
    "sign",
    "adapter",
    "live",
    "fixed",
    "remove",
    "once",
)


def reset(prior):
    blank = (b.f.R == 0).all(-1).astype(float)
    return 0.35 * prior + 0.35 * blank + 0.1 * prior[::-1] + 0.2 * b.s.a.PRIOR


def update(p, rows, anchor):
    for row in rows:
        p = h.unit((p * 31 / 32 + anchor / 32) * row)
    return p


def pair(system, rng):
    base, _head, D, net, _rho, k, wires = system
    rec, g = a.history(rng, wires, 2)
    prior = b.s.trust(net, k, rec, g)
    anchor = reset(prior)
    states = [dict.fromkeys(ARMS, prior) for _ in PATHS]
    for st in states:
        st["once"] = f.hypotheses(prior).sum(0)
    ledger = [[] for _ in PATHS]
    paths = [[] for _ in PATHS]
    for j in range(6):
        v, obs = a.draw(rng, 16, wires, 2)
        blank = b.c.drawsign(rng, (16, 4))
        event = a.start(rng, v)
        x0, _ = l.extended(rng, obs, 8)
        views = []
        for signals in (obs, blank):
            x = x0.clone()
            x[:, -1, :4] = x[:, -1, :4].abs() * b.vec(signals)
            trunk = base.layer(x, 0)
            cue = (trunk[:, -1] @ D).sign()
            x = base.layer(trunk, 1)
            args, plain = a.layer_inputs(base, x)
            views.append((v, signals, event, x, None, cue, args, plain))
        traces = {}
        for i, path in enumerate(PATHS):
            tokens = views[int(path[j])]
            out, acts = {}, {}
            st = states[i]
            for name in ARMS:
                val, record, _ = o.decide(st[name], name, system, tokens)
                out[name], acts[name] = val, record.j
                if name in ("fixed", "remove"):
                    continue
                rows = b.e.likelihood(net, k, record, tokens[1])
                if name == "live":
                    st[name] = o.advance(st[name], rows)
                elif name == "once":
                    st[name] = o.advance(st[name], rows, 0.0)
                else:
                    st[name] = update(st[name], rows, anchor)
                if name == "returning":
                    ledger[i].append((record, tokens[1]))
            row = o.compare(v, out, acts, "returning")
            paths[i].append(row)
            trace = [(acts[n].tobytes(), out[n].tobytes()) for n in ARMS]
            prefix = path[: j + 1]
            assert trace == traces.setdefault(prefix, trace)
    for state, records in zip(states, ledger, strict=True):
        replay = prior
        for record, signs in records:
            replay = update(replay, b.e.likelihood(net, k, record, signs), anchor)
        assert np.array_equal(replay, state["returning"])
    return paths


def trial(seed):
    rng = np.random.default_rng(seed)
    system = a.setup(seed, rng)
    with torch.no_grad():
        sets = [pair(system, rng) for _ in range(3)]

    def combine(i, j):
        return {
            field: {
                name: np.sum([rep[i][j][field][name] for rep in sets], axis=0).tolist()
                for name in ARMS
            }
            for field in ("scores", "diff")
        }

    return [o.total([combine(i, j) for j in range(6)]) for i in range(4)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "returning", 16 * 6 * 3)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
