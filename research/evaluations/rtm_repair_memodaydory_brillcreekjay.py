"""Transport the posterior, with recurrently learned group and mode rates."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_copperpinefinch import (
    TAGS,
    Filter,
    a,
    assignment,
    collect,
    d,
    features,
    grade,
    h,
    live,
    m,
    prefix,
    q,
    read,
    rotation,
    x,
)

SEEDS = range(294901001, 294901009)
SHAPES = ((42, 8), (8, 8), (8,), (10, 8), (8, 8), (8,), (16, 4), (4,))
BASE = np.r_[np.log([0.9, 0.05, 0.05]), np.log(0.42 / 0.58)]
FIRST, SECOND = [np.argsort(g).tolist() for g in m.GROUP[1:3]]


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
    return state, r_out @ o + l


def move(post, logits):
    p = torch.softmax(logits[..., :3], dim=-1)
    u, v, w = [p[..., i, None, None, None] for i in range(3)]
    z = logits[..., 3, None, None, None].sigmoid()
    mixed = u * post + v * post[..., FIRST, :] + w * post[..., SECOND, :]
    return (1 - z) * mixed + z * mixed.flip(-1)


def independent(s, e, r, weights, post):
    w, u, c, v, t, b, o, l = weights
    x = w.T @ e + u.T @ s[:8] + c
    y = v.T @ r + t.T @ s[8:] + b
    new = np.tanh(np.r_[x + y, x - y] / np.sqrt(2.0))
    logits = o.T @ new + l
    p = np.exp(logits[:3] - logits[:3].max())
    group = sum(
        np.eye(10)[idx] * z for idx, z in zip(m.GROUP[:3], p / p.sum(), strict=True)
    )
    f = 1 / (1 + np.exp(-logits[3]))
    return new, np.einsum("hgm,gk,mj->hkj", post, group, [[1 - f, f], [f, 1 - f]])


def training(seed, i, k, corrupt, coef):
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
        Filter(archive, coef, "memory", verify=False).prior(),
        np.stack([z[0] for z in samples]),
        np.stack([z[1] for z in samples]),
        np.stack(targets),
    )


@torch.enable_grad()
def learn(first, coef, n=8):
    sample = [
        training(first + i, i, k, assignment(first, k)[i], coef)
        for i in range(n)
        for k in range(8)
    ]
    start, e, r, l = [torch.from_numpy(np.stack(z)) for z in zip(*sample, strict=True)]
    rng = a.stream(first, 137, 0)
    init = [
        torch.from_numpy(
            rng.normal(size=z) / np.sqrt(z[0]) if len(z) > 1 else np.zeros(z)
        )
        for z in SHAPES
    ]
    init[-2] = torch.zeros_like(init[-2])
    init[-1] = torch.from_numpy(BASE.copy())
    assert sum(v.numel() for v in init) == 628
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
            errors = []
            prior = start
            for j in range(24):
                state, logits = forward(state, e[:, j], r[:, j], params, tag)
                if j >= 4:
                    joint = prior * l[:, j - 4].reshape(-1, 2, 10, 2)
                    norm = joint.sum((1, 2, 3))
                    errors.append(-norm.log().mean())
                    prior = move(joint / norm[:, None, None, None], logits)
            loss = torch.stack(errors).mean()
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models[tag] = [p.detach().numpy() for p in params]
        stats["loss"][tag] = curve
    return models, stats


class Gate:
    def __init__(self, archive, coef, models, tag, certain=False):
        self.tag = tag
        self.arrays = models.get(tag, models["memory"])
        self.w = [torch.from_numpy(a) for a in self.arrays]
        self.state = torch.zeros(16, dtype=torch.float64)
        self.prior = Filter(archive, coef, "memory", certain, False).prior()
        self.direct = self.prior.copy()
        self.alt = np.zeros(16)
        self.err = 0.0
        for e, r in prefix(archive):
            self.write(e, r)

    def check(self, a, b):
        self.err = max(self.err, float(abs(a - b).max()))
        assert self.err < 1e-10

    def write(self, e, r, obs=None):
        self.state, logits = forward(
            self.state, torch.from_numpy(e), torch.from_numpy(r), self.w, self.tag
        )
        if self.tag == "fixed":
            logits = torch.from_numpy(BASE)
        if obs is not None:
            p = self.prior * obs
            self.prior = move(torch.from_numpy(p / p.sum()), logits).numpy()
        if self.tag == "memory":
            z = self.direct if obs is None else self.direct * obs
            self.alt, out = independent(self.alt, e, r, self.arrays, z / z.sum())
            if obs is not None:
                self.direct = out
            self.check(self.state.numpy(), self.alt)
            self.check(self.prior, self.direct)

    def predict(self, row, mask, pack):
        obs = d.like(row, mask)
        mass = self.prior * obs
        ans = read(mass / mass.sum(), mask, pack)
        pred = {self.tag: ans}
        if self.tag == "memory":
            z = self.direct * obs
            direct = read(z / z.sum(), mask, pack)
            self.check(ans, direct)
            assert q.rank(ans) == q.rank(direct)
            pred["direct"] = direct
        self.write(*features(obs, row[6], False), obs)
        snap = (self.state.numpy().tobytes(), self.prior.tobytes(), ans.tobytes())
        return pred, snap


def restore(archive, entries, models, flips, original, coef):
    fixed = [
        (t, y ^ int(flag), bit)
        for (t, y, bit), flag in zip(archive, flips, strict=True)
    ]

    def replay(z, certain=False):
        reader = Gate(z, coef, models, "memory", certain)
        return [reader.predict(*v[:3])[1] for v in entries]

    good = replay(fixed, True)
    assert replay(archive) == original and replay(fixed, True) == good
    return sum(
        q.rank(np.frombuffer(u[-1])) != q.rank(np.frombuffer(v[-1]))
        for u, v in zip(original, good, strict=True)
    )


def run(seed, k, kind, interrupt, coef, corrupt, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = collect(events, k % 2, corrupt)
    entries, err = live(events, archive, k % 2, coef, "memory")
    readers = [
        Gate(archive, coef, models, tag)
        for tag in (*TAGS, "ablated", "negative", "fixed")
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
    changes = restore(archive, entries, models, [corrupt] * 4, trace, coef)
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
    models, stats = learn(seeds[0] + 60000, fit[1])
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
