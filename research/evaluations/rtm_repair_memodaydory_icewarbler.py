"""Separate access to previous responses from changing the policy."""

import json

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d
import torch

f = d.fit
b, z, t = f.b, f.z, f.t
SEEDS = range(100701001, 100701005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "memory4",
    "raw4",
    "adapter4",
    "memory16",
    "raw16",
    "adapter16",
    "calibrated",
    "simple",
    "single",
    "no_feedback",
    "remove",
    "reverse",
)


def eligible(state, anchor, first, joint, lag):
    # Each row uses exactly one likelihood per previous device.
    n = len(first)
    i = np.arange(n)[:, None]
    j = np.arange(n)[None]
    rows = np.where((j + lag < i)[..., None], joint[None], first[None])
    rows = np.where((j < i)[..., None], rows, 1.0)
    return f.prob.unit((0.75 * state + 0.25 * anchor) * rows.prod(1))


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = b.e.likelihood(net, kernel, event, obs)
    record = z.execute(dev, event, event.j)
    joint = b.e.likelihood(net, kernel, record, obs)
    state = st[primary]
    assert all(np.array_equal(v, state) for v in st.values())
    prior = {lag: eligible(state, anchor, first, joint, lag) for lag in (0, 4, 16)}
    final = f.pool.settle("group", state, joint, anchor)
    pre = f.memory.prefix(tokens[5])
    out, act, errors = {}, {}, []
    for name in arms:
        base = name.rstrip("0146")
        lag = int(name[len(base) :] or "0")
        tab, error = d.channel(system, tokens, prior[lag], base, params, pre)
        out[name] = b.decode(net, record, tab)
        act[name] = event.j
        errors.append(error)
        st[name] = final
    return d.grade(dev, out, act, primary, max(errors))


def amend(system, rng, params):
    base, head, _, net, rho, k, wires = system
    old, evidence = f.history(rng, wires, 2)
    dev, obs, event, x, cue, args, plain = f.batch(system, rng, 4)
    record = z.execute(dev, event, event.j)
    first = b.e.likelihood(net, k, event, obs)
    joint = b.e.likelihood(net, k, record, obs)
    request = [a.copy() for a in (old.i, old.j, record.i, record.j)]
    edited = evidence.copy()
    edited[:20] *= -1

    def evaluate(notes, lag):
        p = b.s.trust(net, k, old, notes)
        w = eligible(p, t.g.reset(p), first, joint, lag)
        val = f.write(f.features(w, rho)[0], params["memory"])
        read, y, T, _ = f.memory.circuit(args, b.vec(val), params["memory"][2])
        logits = t.a.replay(base, x, read) @ head
        assert torch.equal(logits.sign(), (plain @ head).sign())
        table = f.read(y.numpy(), cue.numpy())
        pred = b.c.take(b.decode(net, record, table), dev.task)
        return w, T.numpy(), y.numpy(), table, pred

    data = []
    for lag in (0, 4, 16):
        before = evaluate(evidence, lag)
        after = evaluate(edited, lag)
        for notes, prior in ((evidence, before), (edited, after)):
            assert all(
                np.array_equal(a, b)
                for a, b in zip(prior, evaluate(notes, lag), strict=True)
            )
            assert all(
                np.array_equal(a, b)
                for a, b in zip(
                    request, (old.i, old.j, record.i, record.j), strict=True
                )
            )
        data.append(
            [
                int(np.any(before[1] != after[1], axis=(1, 2, 3)).sum()),
                int(((before[-1] >= 0) != (after[-1] >= 0)).sum()),
            ]
        )
    return data


def trial(seed):
    rng = np.random.default_rng(seed)
    system = f.setup(seed, rng)
    with torch.no_grad():
        params = f.calibrate(system, rng)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        rows = [
            d.assess(system, rng, u, v, cut, params, ARMS, "memory", block)
            for (u, v), cut in zip(f.PATHS, cuts, strict=True)
        ]
        return (rows, params), amend(system, rng, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    pairs, edits = zip(*[trial(s) for s in seeds], strict=True)
    out = d.report(pairs, seeds, ARMS)
    out["edits"] = edits
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
