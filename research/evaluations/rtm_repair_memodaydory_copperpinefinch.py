"""Recurrent evidence and relation branches with a shared output budget."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_rainbirchtern import (
    Filter,
    a,
    assignment,
    collect,
    d,
    grade,
    h,
    live,
    m,
    q,
    read,
    x,
)

SEEDS = range(294501001, 294501009)
SHAPES = ((42, 8), (8, 8), (8,), (10, 8), (8, 8), (8,), (16, 40), (40,))
TAGS = ("memory", "late", "isolated")


def features(l, bit, archive):
    e = np.r_[np.log(l.ravel().clip(min=1e-12)), 2 * int(bit) - 1, float(archive)]
    r = l[0, :, 0] - l[0, :, 1] - l[1, :, 0] + l[1, :, 1]
    return e, r


def prefix(archive):
    return [features(t[y][0], bit, True) for t, y, bit in archive]


def rotation(a, b):
    return torch.cat((a + b, a - b), -1) / np.sqrt(2.0)


def forward(s, e, r, weights, tag):
    w, u, c, v, t, b, o, l = weights
    left, right = s.chunk(2, -1)
    if tag == "ablated":
        right = right * 0
    if tag == "negative":
        right = -right
    x = e @ w + left @ u + c
    y = r @ v + right @ t + b
    coupled = torch.tanh(rotation(x, y))
    j, k = torch.tanh(x), torch.tanh(y)
    single = torch.cat((j, k), -1)
    after = rotation(j, k)
    state = single if tag in ("late", "isolated") else coupled
    r_out = after if tag == "late" else coupled
    return state, torch.softmax(r_out @ o + l, dim=-1)


def matrix(s, e, r, weights):
    w, u, c, v, t, b, o, l = weights
    x = w.T @ e + u.T @ s[:8] + c
    y = v.T @ r + t.T @ s[8:] + b
    H = np.block([[np.eye(8), np.eye(8)], [np.eye(8), -np.eye(8)]]) / np.sqrt(2.0)
    new = np.tanh(H @ np.r_[x, y])
    logits = o.T @ new + l
    p = np.exp(logits - logits.max())
    return new, p / p.sum()


def training(seed, i, k, corrupt):
    events = h.release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k), seed
    )
    archive, _ = collect(events, k % 2, corrupt)
    samples = prefix(archive)
    targets = []
    plan = a.stream(seed, 135, k).integers(3, size=20)
    for event, idx in zip(events, plan, strict=True):
        pre = q.tools.prepare(event, x.law(k % 2), np.full((10, 2), 0.05))
        row, _ = q.tools.observe(event, pre, int(idx))
        obs = d.like(row, q.bits(event)[idx])
        targets.append(obs.ravel())
        samples.append(features(obs, row[6], False))
    return (
        np.stack([z[0] for z in samples]),
        np.stack([z[1] for z in samples]),
        np.stack(targets),
    )


@torch.enable_grad()
def learn(first, n=8):
    sample = [
        training(first + i, i, k, assignment(first, k)[i])
        for i in range(n)
        for k in range(8)
    ]
    e, r, l = [torch.from_numpy(np.stack(z)) for z in zip(*sample, strict=True)]
    rng = a.stream(first, 136, 0)
    init = [
        torch.from_numpy(
            rng.normal(size=z) / np.sqrt(z[0]) if len(z) > 1 else np.zeros(z)
        )
        for z in SHAPES
    ]
    assert sum(v.numel() for v in init) == 1240
    models = {}
    stats = {
        "vary": int((r[:, 4:].std(-1) > 1e-10).sum()),
        "nonzero": int((r[:, 4:].abs().sum(-1) > 1e-10).sum()),
        "loss": {},
    }
    for tag in TAGS:
        params = [t.clone().requires_grad_() for t in init]
        optimizer = torch.optim.Adam(params, lr=0.01)
        curve = []
        for _ in range(64):
            optimizer.zero_grad()
            state = e.new_zeros(len(sample), 16)
            prior = e.new_full((len(sample), 40), 0.025)
            errors = []
            for j in range(24):
                if j >= 4:
                    errors.append(-(prior * l[:, j - 4]).sum(-1).log().mean())
                state, prior = forward(state, e[:, j], r[:, j], params, tag)
            loss = torch.stack(errors).mean()
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models[tag] = [p.detach().numpy() for p in params]
        stats["loss"][tag] = curve
    return models, stats


def posterior(prior, likelihood):
    z = prior.reshape(2, 10, 2) * likelihood
    return z / z.sum()


class Reader:
    def __init__(self, archive, models, tag):
        self.tag = tag
        self.arrays = models.get(tag, models["memory"])
        self.w = [torch.from_numpy(v) for v in self.arrays]
        self.state = torch.zeros(16, dtype=torch.float64)
        self.prior = np.full(40, 0.025)
        self.alt = np.zeros(16)
        self.direct = self.prior.copy()
        self.err = 0.0
        if tag != "empty":
            for e, r in prefix(archive):
                self.write(e, r)

    def write(self, e, r):
        self.state, p = forward(
            self.state, torch.from_numpy(e), torch.from_numpy(r), self.w, self.tag
        )
        self.prior = p.numpy()
        if self.tag == "memory":
            self.alt, self.direct = matrix(self.alt, e, r, self.arrays)
            self.err = max(
                self.err,
                float(abs(self.prior - self.direct).max()),
                float(abs(self.alt - self.state.numpy()).max()),
            )
            assert self.err < 1e-10

    def predict(self, row, mask, pack):
        obs = d.like(row, mask)
        ans = read(posterior(self.prior, obs), mask, pack)
        pred = {self.tag: ans}
        if self.tag == "memory":
            mirror = read(posterior(self.direct, obs), mask, pack)
            self.err = max(self.err, float(abs(ans - mirror).max()))
            assert q.rank(ans) == q.rank(mirror) and self.err < 1e-10
            pred["direct"] = mirror
        self.write(*features(obs, row[6], False))
        snap = (self.state.numpy().tobytes(), self.prior.tobytes(), ans.tobytes())
        return pred, snap


def restore(archive, entries, models, flips, original):
    fixed = [
        (t, y ^ int(flag), bit)
        for (t, y, bit), flag in zip(archive, flips, strict=True)
    ]

    def replay(z):
        reader = Reader(z, models, "memory")
        return [reader.predict(*v[:3])[1] for v in entries]

    good = replay(fixed)
    assert replay(archive) == original and replay(fixed) == good
    return sum(
        q.rank(np.frombuffer(u[-1])) != q.rank(np.frombuffer(v[-1]))
        for u, v in zip(original, good, strict=True)
    )


def run(seed, k, kind, interrupt, coef, corrupt, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(events, k % 2, corrupt)
    entries, err = live(events, archive, k % 2, coef, "memory")
    readers = [
        Reader(archive, models, tag) for tag in (*TAGS, "ablated", "negative", "empty")
    ]
    other = Filter(archive, coef, "separate", verify=False)
    trace = []
    for row, mask, pack, pred, _ in entries:
        plain = pred["memory"]
        pred.clear()
        for reader in readers:
            value, snap = reader.predict(row, mask, pack)
            pred.update(value)
            if reader.tag == "memory":
                trace.append(snap)
        pred["plain"] = plain
        pred["separate"] = read(
            other.advance([d.like(row, mask)] * 2, row[6]), mask, pack
        )
    out = grade({"memory": (archive, logs, entries)})
    changes = restore(archive, entries, models, [corrupt] * 4, trace)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(err, readers[0].err),
        revised=changes,
    )
    return out


def batch(first, i, coef, models):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    models, stats = learn(seeds[0] + 60000)
    reports = [batch(seeds[0], i, fit[1], models) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
        "stats": stats,
        "models": {k: [v.tolist() for v in vs] for k, vs in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
