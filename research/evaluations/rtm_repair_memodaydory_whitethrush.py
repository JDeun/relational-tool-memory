"""Write a compatibility statistic inside the recurrent state before key selection."""

import json

import numpy as np
import rtm_repair_memodaydory_orangelark as gen
import rtm_repair_memodaydory_teakgrebe as old
import torch

m, b, w = old.m, old.b, old.w
SEEDS = range(105101001, 105101007)


def signals(p, rho, bits, q, t):
    mu, z, cross = gen.env.moments(q, t)
    return gen.signed(p, rho, bits), z, abs(cross - z[:, :, None] * mu[:, None]).max(-1)


def choose(s, signal, rule, direct=False):
    a, z, impact = signal
    tau, task, _gain = rule
    if not direct:
        temp = s.clone().view(len(s), 12, 2)
        temp[:, :11] += b.vec(np.stack([a, z], -1))
        a, z = (temp - s.reshape(len(s), 12, 2))[:, :11].numpy().transpose(2, 0, 1)
    active = (a * z).sum(1).round(12) > tau
    score = abs(a[active])
    if task:
        score *= impact[active]
    idx = np.argsort(-score.round(12), axis=1, kind="stable")[:, :4]
    val = np.stack([(idx + 1) / 12, np.take_along_axis(a[active], idx, 1)], -1)
    return active, b.vec(val)


def plain(args, s):
    q, k, v, _, beta = args
    for j in range(3):
        key = k[:, 7, j]
        step = beta[:, 7, j, :, None] * (v[:, 7, j] - w.project(s, key))
        s = s + w.outer(key, step)
    return torch.where((k != 0).any(dim=(1, 2, 4))[..., None], w.read(s, q[:, 7]), 0.0)


def table(n, active, val):
    tab = np.full((n, 16), 1 / 16)
    if active.any():
        tab[active] = m.read(val.numpy(), np.ones((int(active.sum()), 4)))
    return tab


def circuit(args, signal, rule, direct=False, terminal=True, pre=None):
    s, _, reads = m.f.prefix(args) if pre is None else pre
    active, val = choose(s, signal, rule, direct)
    y = torch.empty_like(reads[0])

    def cut(mask):
        return tuple(a[mask] for a in args)

    if active.any():
        y[active], val, *_ = old.tail(
            cut(active), s[active], val, rule[2], direct, 0, terminal
        )
    if not active.all():
        y[~active] = plain(cut(~active), s[~active])
    return torch.stack([*reads, y], 1), table(len(s), active, val), active, val


def trial(seed):
    rng = np.random.default_rng(seed)
    args, _ = m.f.draw(seed)
    s, _, _ = m.f.prefix(args)
    n = len(s)
    signal = signals(
        rng.dirichlet(np.ones(22), n),
        0.88,
        gen.c.drawsign(rng, (n, 4)),
        rng.dirichlet(np.ones(96), n),
        rng.normal(size=(n, 96, 4)),
    )
    rule = (0.0, 1, 1.0)
    y, t, on, v = circuit(args, signal, rule)
    clean = plain(args, s)
    opposite = circuit(args, (-signal[0], *signal[1:]), rule)[2]
    omit = circuit(args, signal, (2.0, 1, 1.0))
    assert (
        not omit[2].any()
        and np.all(omit[1] == 1 / 16)
        and np.array_equal(~on, opposite)
    )
    baseline = choose(s, signal, (0.0, 0, 1.0))[1]
    changed = int(((v[:, :, 0] - baseline[:, :, 0]).abs() > 1e-8).sum())
    errors = [float(abs(clean - y[:, -1]).max()), float(abs(omit[0] - y).max())]
    for direct, terminal in [(True, True), (False, False)]:
        a, z, active, val = circuit(args, signal, rule, direct, terminal)
        assert np.array_equal(active, on)
        errors.extend(
            [
                float(abs(a - y).max()),
                float(abs(z - t).max()),
                float(abs(val - v).max()),
            ]
        )
    assert max(errors) < 1.0e-10
    return [int(on.sum()), changed, max(errors)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
