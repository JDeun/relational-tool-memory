"""Use actual responses to update departure or return hypotheses."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_sunsetcrake as d
import rtm_repair_memodaydory_tawnyshear as model
import torch

g, layer = d.gen, d.layer
SEEDS = range(113901001, 113901005)
ARMS = (
    "memory",
    "external",
    "matched",
    "raw",
    "adapter",
    "no_feedback",
    "remove",
    "reverse",
    "output",
    "legacy",
    "baseline",
)


def assign(name, params):
    if name in ("legacy", "baseline"):
        return g.scan, params[0], "memory" if name == "legacy" else "raw"
    return model.scan, params[1], name


def block(system, tokens, st, p, anchor, params, arms, primary, fixed):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = g.evidence(net, kernel, event, obs)
    out, actlog, errors = {}, {}, []
    for name in arms:
        scan, par, mode = assign(name, params)
        pair, e = par["pair"], par["eps"]
        weights = scan(st[name], first, pair, e)[0]
        j, record, out[name], error = d.act(system, tokens, weights, mode, e, fixed)
        errors.append(error)
        actlog[name] = j
        st[name] = scan(st[name], g.evidence(net, kernel, record, obs), pair, e)[1]
    for tab in (st, out, actlog):
        assert np.array_equal(tab[primary], tab["external"])
    return d.e.grade(dev, out, actlog, primary, max(errors))


def assess(
    system,
    rng,
    u,
    shift,
    cut,
    params,
    rate,
    fixed,
    arms=ARMS,
    primary="memory",
    executor=block,
):
    net, _, k, wires = system[3:]
    old, g0 = layer.history(rng, wires, u, rate)
    p = [layer.start(net, k, old, g0, par) for par in params]
    anchor = None
    st = {n: g.reset(p[int(n not in ("legacy", "baseline"))], 35) for n in arms}
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = [
        step(st, layer.batch(system, rng, mode, rate))
        for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(d.N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = layer.batch(system, rng, m, rate)
        stay = layer.batch(system, other, shift, rate)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    for name in arms:
        for x, y in zip(groups[0][-1][name], groups[1][-1][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [d.splice(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = d.g.o.total(rows)
    total.update(
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    with torch.no_grad():
        params = model.learn(rng, system[3], system[5], system[6], rate)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        rows = [
            assess(system, rng, u, v, cut, params, rate, False)
            for (u, v), cut in zip(layer.data.PATHS, cuts, strict=True)
        ]
        return rows, params


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return d.d.report(
        [trial(s, r) for s, r in zip(seeds, layer.data.RATES, strict=True)], seeds, ARMS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
