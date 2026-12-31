"""A trainable signed evidence trace changes the internal mode transition."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_blueheathfinch import (
    GROUP,
    Filter,
    a,
    classify,
    compress,
    d,
    damage,
    expand,
    h,
    m,
    moments,
    predict,
    q,
    score,
    transfer,
    transition,
    variant,
    visible,
    x,
)
from rtm_repair_memodaydory_snowybrookjay import answers, samples

SEEDS = range(300901001, 300901009)
NAMES = ("memory", "local", "small", "full")


def size(tag):
    return {"small": 30, "full": 40, "fixed": 40}.get(tag, 31)


def project(prior, n):
    if n == 40:
        return prior
    u, v = prior.sum(-1).unbind(1)
    left, right = (prior[..., 0] - prior[..., 1]).unbind(1)
    a, b, d = u + v, left + right, left - right
    c = a * (u - v).sum(1, keepdim=True) if n == 31 else b * d / a.clamp(min=1e-300)
    c = torch.minimum(a - abs(b - d), torch.maximum(-a + abs(b + d), c))
    return (
        torch.stack(
            [
                torch.stack((a + b + d + c, a - b - d + c), -1),
                torch.stack((a + b - d - c, a - b + d - c), -1),
            ],
            1,
        )
        / 4
    )


def dense(prior, obs, masks, tabs, signs, tag, w):
    out = []
    states = []
    r = u = prior.new_zeros(len(prior))
    for t in range(obs.shape[1]):
        p = project(prior, size(tag))
        joint = p * obs[:, t]
        norm = joint.sum((1, 2, 3))
        post = joint / norm[:, None, None, None]
        out.append(answers(post, masks[:, t], tabs[:, t]))
        base = (p.sum((1, 3)) * obs[:, t, 0].mean(-1)).sum(1)
        e = norm / base - 1
        r = (0 if tag == "local" else 0.8) * r + u * e
        u = signs[:, t]
        rho = 0.16 + 0.6 * torch.tanh(w[0] + w[1] * e + w[2] * u * r)
        mix = 0.9 * post + 0.05 * (post[:, :, GROUP[1]] + post[:, :, GROUP[2]])
        z = (1 - rho[:, None, None, None]) / 2
        prior = (1 - z) * mix + z * mix.flip(-1)
        states.append(prior)
    return torch.stack(out, 1), torch.stack(states, 1)


@torch.enable_grad()
def learn(first, coef, n=8):
    p, e, _, l, masks, tabs, _, _, y = samples(first, coef, n)
    weights = {}
    history = {}
    for tag in NAMES:
        w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.03)
        curve = []
        for _ in range(16):
            opt.zero_grad()
            pred, _ = dense(p, l, masks, tabs, e[:, 4:, 40], tag, w)
            loss = ((pred - y) ** 2).sum(-1).mean()
            curve.append(loss.item())
            loss.backward()
            opt.step()
        weights[tag] = w.detach().numpy().copy()
        history[tag] = curve
    return weights, history


class State:
    def __init__(self, start, weights, tag):
        self.s = compress(moments(start), size(tag))
        self.tag = tag
        self.w = weights.get(tag, weights["memory"])
        self.r = self.u = 0.0
        if tag == "readout":
            self.next = self.s.copy()

    def step(self, row, mask, pack):
        v = expand(self.s)
        a, b, d = v[:3]
        l, h = row[3].T
        e = ((l - h) @ np.where(mask, d, b)) / ((l + h) @ a)
        self.r = (0.0 if self.tag == "local" else 0.8) * self.r + self.u * e
        self.u = 2 * int(row[6]) - 1
        r = 0.0 if self.tag == "zero" else -self.r if self.tag == "negative" else self.r
        w = self.w
        rho = (
            0.16
            if self.tag in ("fixed", "compressed")
            else 0.16 + 0.6 * np.tanh(w[0] + w[1] * e + w[2] * r * self.u)
        )
        y, z, _, _ = transition(v, row, mask, pack, rho)
        if self.tag == "readout":
            y = transition(expand(self.next), row, mask, pack)[0]
            self.next = compress(z, 31)
            z = transition(v, row, mask, pack)[1]
        self.s = compress(z, self.s.size)
        return y

    def snapshot(self, y):
        return self.s.tobytes(), np.array([self.r, self.u]).tobytes(), y.tobytes()


def cross(start, entries, tag, weights):
    raw = [
        (d.like(row, mask), mask, pack[2], 2.0 * int(row[6]) - 1.0)
        for row, mask, pack, _, _ in entries
    ]
    tensors = [torch.from_numpy(np.stack(v)[None]) for v in zip(*raw, strict=True)]
    pred, states = dense(
        torch.from_numpy(start[None]), *tensors, tag, torch.from_numpy(weights[tag])
    )
    error = 0.0
    for v, ans, z in zip(entries, pred[0].numpy(), states[0].numpy(), strict=True):
        s = compress(moments(z), size(tag))
        error = max(
            error,
            float(abs(ans - v[3]["memory"]).max()),
            float(abs(s - np.frombuffer(v[4][0])).max()),
        )
        assert q.rank(ans) == q.rank(v[3]["memory"])
        if tag == "memory":
            v[3]["direct"] = ans
    assert error < 1e-10
    return error


def restore(ar, coef, flips, weights, entries):
    clean = [(t, y ^ int(b), s) for (t, y, s), b in zip(ar, flips, strict=True)]

    def replay(archive, certain):
        reader = State(
            Filter(archive, coef, "once", certain, False).prior(), weights, "memory"
        )
        return [reader.snapshot(reader.step(*v[:3])) for v in entries]

    before = [v[4] for v in entries]
    good = replay(clean, True)
    assert before == replay(ar, False) and good == replay(clean, True)
    return sum(
        q.rank(np.frombuffer(l[-1])) != q.rank(np.frombuffer(r[-1]))
        for l, r in zip(before, good, strict=True)
    )


def run(seed, k, kind, interrupt, coef, flips, weights):
    paths = []
    error = 0.0
    names = (*NAMES, "fixed")
    for tag in names:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        ar, logs = transfer(events, k % 2, flips)
        start = Filter(ar, coef, "once", verify=False).prior()
        state = State(start, weights, tag)
        if tag == "memory":
            archive = ar
            other = [
                State(start, weights, j)
                for j in (
                    "fixed",
                    "compressed",
                    "zero",
                    "negative",
                    "local",
                    "full",
                    "readout",
                )
            ]
        entries = []
        for event in events:
            v = expand(state.s)
            pre = q.tools.prepare(event, x.law(k % 2), visible(v, False))
            masks = q.bits(event)
            i = q.rank(predict(v, masks, pre).max(2).sum(1))
            row, known = q.tools.observe(event, pre, i)
            mask = masks[i]
            pack = q.v.packet(row, known, pre[2])
            y = state.step(row, mask, pack)
            pred = {"memory": y}
            if tag == "memory":
                pred["direct"] = y
                for b in other:
                    pred["shared_" + b.tag] = b.step(row, mask, pack)
            entries.append((row, mask, pack, pred, state.snapshot(y)))
        paths.append((logs, entries))
        if tag in NAMES:
            error = max(error, cross(start, entries, tag, weights))
    main = paths[0][1]
    routes = {key: (0, key) for key in main[0][3]}
    routes.update({tag: (i, "memory") for i, tag in enumerate(names) if i})
    out, _ = score(paths, routes)
    revised = restore(archive, coef, flips, weights, main)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=revised,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    weights, history = learn(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                weights,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": history,
        "coeff": {k: v.tolist() for k, v in weights.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
