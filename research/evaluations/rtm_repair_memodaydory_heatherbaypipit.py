"""Share the change in belief with the next hidden-state transition."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_brillcreekjay import (
    BASE,
    SHAPES,
    features,
    forward,
    independent,
    move,
    prefix,
)
from rtm_repair_memodaydory_maplehilltern import (
    Filter,
    a,
    classify,
    d,
    damage,
    grade,
    h,
    live,
    m,
    q,
    read,
    transfer,
    variant,
    x,
)

SEEDS = range(296701001, 296701009)
TAGS = ("memory", "original", "instant", "recent", "constant")
STEPS = (0, 4, 8, 16, 32, 64)


def training(seed, i, k, flips, coef):
    events = h.release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k), seed
    )
    archive, _ = transfer(events, k % 2, flips)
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
        Filter(archive, coef, "once", verify=False).prior(),
        np.stack([z[0] for z in samples]),
        np.stack([z[1] for z in samples]),
        np.stack(targets),
    )


def contrast(delta):
    return (
        delta[..., 0, :, 0]
        - delta[..., 0, :, 1]
        - delta[..., 1, :, 0]
        + delta[..., 1, :, 1]
    )


def layer(state, e, r, w, tag, delta):
    if tag == "constant":
        return state, w[0]
    if tag in ("instant", "recent"):
        state = state * 0
    if tag not in ("original", "recent") and delta is not None:
        r = r + 4 * contrast(delta)
    return forward(state, e, r, w, tag)


def loss_at(data, params, tag):
    prior, e, r, l = data
    state = e.new_zeros(len(e), 16)
    errors = []
    for j in range(24):
        if j < 4:
            state, _ = layer(state, e[:, j], r[:, j], params, tag, None)
            continue
        joint = prior * l[:, j - 4].reshape(-1, 2, 10, 2)
        norm = joint.sum((1, 2, 3))
        errors.append(-norm.log().mean())
        post = joint / norm[:, None, None, None]
        state, logits = layer(state, e[:, j], r[:, j], params, tag, post - prior)
        prior = move(post, logits)
    return torch.stack(errors).mean()


def samples(first, coef, n):
    rows = [
        training(first + i, i, k, damage(first + i, k, variant(first, k, i)), coef)
        for i in range(n)
        for k in range(8)
    ]
    return [torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True)]


@torch.enable_grad()
def learn(first, coef, n=8):
    data = samples(first, coef, n)
    held = samples(first + 10000, coef, n)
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

    stats = {"loss": {}, "grid": {}}
    for tag in TAGS:
        params = [
            t.clone().requires_grad_()
            for t in (init[-1:] if tag == "constant" else init)
        ]
        optimizer = torch.optim.Adam(params, lr=0.01)
        best = None
        curve = []
        grid = []
        for step in range(65):
            if step in STEPS:
                with torch.no_grad():
                    val = loss_at(held, params, tag).item()
                grid.append(val)
                if best is None or val < best[0]:
                    best = (val, [p.detach().numpy().copy() for p in params])
            if step == 64:
                break
            optimizer.zero_grad()
            loss = loss_at(data, params, tag)
            curve.append(loss.item())
            loss.backward()
            optimizer.step()
        models[tag] = best[1]
        stats["loss"][tag] = curve
        stats["grid"][tag] = grid
    return models, stats


class Gate:
    def __init__(self, archive, coef, models, tag, certain=False):
        self.tag = tag
        self.arrays = models.get(tag, models["memory"])
        self.w = [torch.from_numpy(a) for a in self.arrays]
        self.state = torch.zeros(16, dtype=torch.float64)
        self.prior = Filter(archive, coef, "once", certain, False).prior()
        self.direct = self.prior.copy()
        self.alt = np.zeros(16)
        self.err = 0.0
        for e, r in prefix(archive):
            self.write(e, r)

    def check(self, a, b):
        self.err = max(self.err, float(abs(a - b).max()))
        assert self.err < 1e-10

    def write(self, e, r, obs=None):
        post = None
        if obs is not None:
            mass = self.prior * obs
            post = mass / mass.sum()
        delta = None if post is None else torch.from_numpy(post - self.prior)
        self.state, logits = layer(
            self.state,
            torch.from_numpy(e),
            torch.from_numpy(r),
            self.w,
            self.tag,
            delta,
        )
        if self.tag == "fixed":
            logits = torch.from_numpy(BASE)
        if obs is not None:
            self.prior = move(torch.from_numpy(post), logits).numpy()
        if self.tag == "memory":
            z = self.direct if obs is None else self.direct * obs
            z = z / z.sum()
            if obs is not None:
                update = np.einsum(
                    "hgm,h,m->g", z - self.direct, [1.0, -1.0], [1.0, -1.0]
                )
                r = r + 4 * update
            self.alt, out = independent(self.alt, e, r, self.arrays, z)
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


def run(seed, k, kind, interrupt, coef, flips, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    archive, logs = transfer(events, k % 2, flips)
    entries, err = live(events, archive, k % 2, coef, "once")
    readers = [
        Gate(archive, coef, models, tag)
        for tag in (*TAGS, "ablated", "negative", "fixed")
    ]
    other = Filter(archive, coef, "memory", verify=False)
    ignore = Filter(archive, coef, "discard", verify=False)
    trace = []
    for row, mask, pack, pred, _ in entries:
        plain = pred["memory"]
        pred.clear()
        for reader in readers:
            value, snap = reader.predict(row, mask, pack)
            pred.update(value)
            if reader.tag == "memory":
                trace.append(snap)
        pred["once"] = plain
        pred["discard"] = read(ignore.advance([d.like(row, mask)], row[6]), mask, pack)
        pred["six"] = read(other.advance([d.like(row, mask)] * 6, row[6]), mask, pack)
    out = grade({"memory": (archive, logs, entries)})
    changes = restore(archive, entries, models, flips, trace, coef)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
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
            damage(first + i, k, variant(first, k, i)),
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
