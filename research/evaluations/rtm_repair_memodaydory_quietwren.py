"""Closed loop with no access to hypothetical outcomes or the switch labels."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_blackhawk as route
import rtm_repair_memodaydory_cinnamondove as d
import torch

gen, learn, fit = route.gen, route.gen, route.fit
choose, paired, b, g, c, z, N = d.choose, d.paired, d.b, d.g, d.c, d.z, d.N
SEEDS = range(110901001, 110901005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "matched",
    "adapter_key",
    "no_feedback",
    "flip",
    "naive",
    "value",
    "remove",
    "reverse",
    "output",
)


def scan(s, like, name, params):
    return gen.scan(s, like, params["pair"], 0 if name == "naive" else params["eps"])


def act(system, tokens, p, name, pre, eps):
    dev, obs, event, x, cue, args, plain = tokens
    base, head, _, net, rho, k, _ = system
    bits = cue.numpy()
    err = 0.0
    live = None
    if name in ("memory", "value"):
        a = (
            gen.signed(p, rho, bits)
            if name == "memory"
            else 0.04 * np.tanh(args[2][:, 7].flatten(1)[:, :11].numpy())
        )
        y, live, _ = route.circuit(args, a, net, event, eps, pre)
        logits = fit.a.replay(base, x, y) @ head
        err = float(abs(logits - plain @ head).max())
        assert err < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
        tab = route.full(route.recover(live, args)[0]) / 16
    elif name in ("adapter", "adapter_key"):
        raw = fit.t.tree(p @ gen.P @ k[15].T, bits)
        mass = 1 - eps
        if name == "adapter_key":
            mass = route.external(net, event, gen.signed(p, rho, bits), args, eps)[1][
                :, None
            ]
        tab = mass * raw + (1 - mass) / 16
    elif name == "remove":
        tab = np.full((len(p), 16), 1 / 16)
    elif name in ("raw", "naive"):
        err_rate = eps if name == "raw" else 0.0
        tab = (1 - err_rate) * fit.t.tables(k, p @ gen.P, obs) + err_rate / 16
    else:
        if name == "reverse":
            bits = bits * np.array([-1, 1, 1, 1])
        if name == "matched":
            bits = obs
        variant = "zero" if name == "no_feedback" else name
        coeff, _ = route.external(
            net, event, gen.signed(p, rho, bits), args, eps, variant
        )
        tab = route.full(coeff) / 16
    return (
        (event.j if name == "output" else route.choose(net, event, dev, tab)),
        live,
        tab,
        err,
    )


def finish(net, rec, live, args, tab):
    if live is not None:
        tab = route.full(route.recover(live, args)[0]) / 16
    return b.decode(net, rec, tab).round(12)


def block(system, tokens, st, p, anchor, params, arms=ARMS, primary="memory"):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = gen.evidence(net, kernel, event, obs)
    pre = fit.memory.prefix(tokens[5])
    out, actlog, errors = {}, {}, []
    for name in arms:
        weights = scan(st[name], first, name, params)[0]
        j, live, tab, error = act(system, tokens, weights, name, pre, params["eps"])
        errors.append(error)
        record = z.execute(dev, event, j)
        out[name] = finish(net, record, live, tokens[5], tab)
        actlog[name] = j
        joint = gen.evidence(net, kernel, record, obs)
        st[name] = scan(st[name], joint, name, params)[1]
    assert np.array_equal(st[primary], st["external"]) and np.array_equal(
        actlog[primary], actlog["external"]
    )
    assert np.array_equal(out[primary], out["external"])
    return grade(dev, out, actlog, primary, max(errors))


def grade(dev, out, act, primary, error):
    row = g.o.compare(dev, out, act, primary)
    truth, side, seen = c.query(dev, dev.task)
    good = {
        k: c.infer(c.take(val, dev.task), side, seen) == truth for k, val in out.items()
    }
    return (
        row,
        good,
        dev.task,
        act,
        error,
        {k: (act[k], c.take(val, dev.task) >= 0) for k, val in out.items()},
    )


def splice(first, last, cut, arms, primary):
    def link(a, b):
        return np.concatenate((a[cut:], b[:cut]))

    q = link(first[2], last[2])
    ok = {name: link(first[1][name], last[1][name]) for name in arms}
    act = {name: link(first[3][name], last[3][name]) for name in arms}
    assert paired.grade(first[1], first[2]) == first[0]["scores"]
    a = ok[primary].all(-1)

    def changes(v):
        z = v.all(-1)
        return [
            [int(((q == j) & a & ~z).sum()), int(((q == j) & ~a & z).sum())]
            for j in range(3)
        ]

    return {
        "revision": {k: changes(v) for k, v in ok.items()},
        "scores": paired.grade(ok, q),
        "diff": {k: int((v != act[primary]).sum()) for k, v in act.items()},
        "parts": {n: v.all(-1).sum(-1).tolist() for n, v in ok.items()},
    }


def assess(
    system, rng, u, shift, cut, params, arms=ARMS, primary="memory", executor=block
):
    net, _, k, wires = system[3:]
    old, g0 = gen.history(rng, wires, u)
    p = gen.prior(net, k, old, g0)
    anchor = None
    st = {n: learn.reset(p, 35) for n in arms}
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary)

    prefix = [
        step(st, gen.batch(system, rng, mode))
        for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = gen.batch(system, rng, m)
        stay = gen.batch(system, other, shift)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    for name in arms:
        for x, y in zip(groups[0][-1][name], groups[1][-1][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [splice(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = g.o.total(rows)
    total.update(
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, calibrate=learn.calibrate, arms=ARMS, primary="memory", executor=block):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = calibrate(system, rng)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        return [
            assess(system, rng, u, v, cut, params, arms, primary, executor)
            for (u, v), cut in zip(gen.PATHS, cuts, strict=True)
        ], params


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return d.report([trial(seed) for seed in seeds], seeds, ARMS)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
