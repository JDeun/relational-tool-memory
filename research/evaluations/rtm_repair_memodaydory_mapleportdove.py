"""Fold paired likelihood projections only after training the full model."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_snowybrookjay import (
    BASE,
    SHAPES,
    Gate,
    a,
    classify,
    contrast,
    d,
    damage,
    grade,
    h,
    loss_at,
    m,
    move,
    q,
    read,
    samples,
    transfer,
    variant,
    x,
)

SEEDS = range(299301001, 299301009)


def fold(weights):
    w, u, c, v, t, b, o, l = weights
    left, right = w[:40].reshape(2, 10, 2, 8)
    common = (left + right).sum(1) / 2
    dl = left[:, 0] - left[:, 1]
    dr = right[:, 0] - right[:, 1]
    diff = np.stack([dl + dr, dl - dr], 1) / 2
    lookup = np.array([c + i * w[40] + j * w[41] for i in (-1, 1) for j in (0, 1)])
    head = np.column_stack((o[:, 0] - o[:, 2], o[:, 1] - o[:, 2], o[:, 3]))
    offsets = np.r_[l[:2] - l[2], l[3]]
    result = (common, diff, lookup, u, v, t, b, head, offsets)
    assert sum(z.size for z in weights) == 628 and sum(z.size for z in result) == 539
    assert sum(z.size for z in (common, diff[:, 0], u, v, t, head)) == 416
    return result


def update(state, e, r, packed):
    common, diff, lookup, u, v, t, b, head, offsets = packed
    first, second = e[:40].reshape(2, 10, 2)
    swap = first[:, 0] != second[:, 0]
    assert np.array_equal(np.where(swap[:, None], first[:, ::-1], first), second)
    j = 2 * int(e[40] > 0) + int(e[41])
    x0 = (
        first.sum(1) @ common
        + (first[:, 0] - first[:, 1]) @ diff[np.arange(10), swap.astype(int)]
    )
    left = x0 + state[:8] @ u + lookup[j]
    right = r @ v + state[8:] @ t + b
    out = np.tanh(np.r_[left + right, left - right] / np.sqrt(2))
    z = out @ head + offsets
    return out, np.r_[z[:2], 0.0, z[2]]


class Packed(Gate):
    def __init__(self, archive, coef, models, compact, certain=False):
        self.compact = compact
        self.cs = np.zeros(16)
        self.cp = None
        super().__init__(archive, coef, models, "memory", certain)

    def write(self, e, r, obs=None):
        if self.cp is None:
            self.cp = self.prior.copy()
        raw = r
        if obs is not None:
            joint = self.cp * obs
            post = joint / joint.sum()
            raw = r + 4 * contrast(post - self.cp)
        self.cs, z = update(self.cs, e, raw, self.compact)
        if obs is not None:
            self.cp = move(torch.from_numpy(post), torch.from_numpy(z)).numpy()
        super().write(e, r, obs)
        self.check(self.cs, self.state.numpy())
        self.check(self.cp, self.prior)
        self.check(self.cp, self.direct)

    def predict(self, row, mask, pack):
        mass = self.cp * d.like(row, mask)
        ans = read(mass / mass.sum(), mask, pack)
        ref, snap = super().predict(row, mask, pack)
        for y in ref.values():
            self.check(y, ans)
            assert q.rank(y) == q.rank(ans)
        pred = {"memory": ans, "direct": ref["direct"], "dense": ref["memory"]}
        return pred, (self.cs.tobytes(), self.cp.tobytes(), ans.tobytes(), snap)


def run(seed, k, kind, interrupt, coef, flips, models, compact):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = transfer(events, k % 2, flips)
    agent = Packed(archive, coef, models, compact)
    baseline = Gate(archive, coef, models, "fixed")
    entries = []
    for event in events:
        pre = q.tools.prepare(event, x.law(k % 2), agent.cp.sum(0))
        masks = q.bits(event)

        def forecast(g, masks=masks, pre=pre):
            return x.forecast(g, masks, pre[2], pre[4])

        p = forecast(agent.cp)
        idx = x.select(p)
        for g in (agent.prior, agent.direct):
            alt = forecast(g)
            agent.check(p, alt)
            assert idx == x.select(alt)
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        pred, snap = agent.predict(row, mask, pack)
        pred.update(baseline.predict(row, mask, pack)[0])
        entries.append((row, mask, pack, pred, snap))
    out = grade({"memory": (archive, logs, entries)})
    clean = [(t, y ^ int(f), b) for (t, y, b), f in zip(archive, flips, strict=True)]

    def replay(z, certain):
        other = Packed(z, coef, models, compact, certain)
        trace = [other.predict(*v[:3])[1] for v in entries]
        agent.err = max(agent.err, other.err)
        return trace

    original = [v[-1] for v in entries]
    good = replay(clean, True)
    assert original == replay(archive, False) and good == replay(clean, True)
    revised = sum(
        q.rank(np.frombuffer(t[2])) != q.rank(np.frombuffer(w[2]))
        for t, w in zip(original, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=agent.err,
        revised=revised,
    )
    return out


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    rng = a.stream(first, 137, 0)
    init = [
        torch.from_numpy(
            rng.normal(size=z) / np.sqrt(z[0]) if len(z) > 1 else np.zeros(z)
        )
        for z in SHAPES
    ]
    init[-2] = torch.zeros_like(init[-2])
    init[-1] = torch.from_numpy(BASE.copy())
    params = [z.requires_grad_() for z in init]
    optimizer = torch.optim.Adam(params, lr=0.01)
    history = []
    for _ in range(8):
        optimizer.zero_grad()
        loss = loss_at(data, params, "memory")
        history.append(loss.item())
        loss.backward()
        optimizer.step()
    return [z.detach().numpy().copy() for z in params], history


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    weights, curve = train(first + 60000, fit[1])
    compact = fold(weights)
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                {"memory": weights},
                compact,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [z.tolist() for z in fit],
        "curve": curve,
        "dense": [z.tolist() for z in weights],
        "packed": [z.tolist() for z in compact],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
