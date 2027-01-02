"""Joint linear heads with a rank-constrained, single-state memory write."""

import json

import numpy as np
import rtm_repair_memodaydory_paleharrier as j
import torch

p, d, c, vec = j.p, j.d, j.c, j.vec
SEEDS = range(86901001, 86901004)
NAMES = ("two", "four", "six")
MODES = (*NAMES, "add", "linear", "deep")


def projections(head):
    q, _ = torch.linalg.qr(head)
    return {k: q[:, :r] @ q[:, :r].T for k, r in zip(NAMES, (2, 4, 6), strict=True)}


def state(proj, pack, w, key):
    base, x, y = pack
    v = x @ w[0] + y @ w[1]
    if key in proj:
        return v + (base - v) @ proj[key]
    if key == "add":
        return base + v
    if key == "deep":
        return v.tanh()
    assert key == "linear"
    return v


def learn(proj, pack, target, initial, ix, key):
    w = [v.clone().requires_grad_() for v in initial]
    opt = torch.optim.Adam(w, lr=0.025)
    for ids in ix:
        opt.zero_grad(set_to_none=True)
        v = state(proj, [a[ids] for a in pack], w, key) @ w[2]
        loss = (v - target[ids]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(w, 1.0)
        opt.step()
    return [a.detach() for a in w]


def data(system, rng, ep):
    net, head, m = system
    dev = ep.dev
    q = dev.task
    s, t, record = j.evidence(ep, m)
    u = c.take(s @ m.target, q)
    v = c.take(t @ m.target, q)
    amended = record._replace(y=-record.y)
    change = c.take(d.read(m, s, amended[1:]) @ m.target, q)
    both = j.pair(net, head, rng, dev)
    return both, vec(u), vec(v - u), vec(change - u), t


def train(system, rng, proj):
    batches = []
    for i in (0, 1, 2, 3):
        ep = p.draw(rng, 128, i)
        both, u, v, _, _ = data(system, rng, ep)
        truth = c.query(ep.dev, ep.dev.task)[0].prod(-1)
        batches.append((both, u, v, vec(truth)))
    u, v, target = [torch.cat([item[k] for item in batches]) for k in (1, 2, 3)]
    ix = torch.tensor(rng.integers(512, size=(128, 64)))
    initial = [
        vec(rng.normal(0, 0.12, size=shape)) for shape in ((4, 8), (4, 8), (8, 4))
    ]
    bank = {}
    for key in ("free", "linked"):
        base = torch.cat([item[0][key][0] for item in batches])
        bank[key] = {
            name: learn(proj, (base, u, v), target, initial, ix, name) for name in MODES
        }
    return bank


def check(rng, system, bank, proj, ep):
    _, head, m = system
    dev = ep.dev
    q = dev.task
    both, u, v, correction, t = data(system, rng, ep)
    out = {}
    for key, (base, obs, logits) in both.items():
        pack = base, u, v
        held = {k: state(proj, pack, w, k) for k, w in bank[key].items()}
        scores = {k: held[k] @ bank[key][k][2] for k in held}
        w = bank[key]["six"]
        full = t if key == "free" else j.more(m, t, obs[:, :4].numpy())
        scores["direct"] = vec(c.take(full @ m.target, q))
        scores["plain"] = u + v
        a = proj["six"] @ w[2]
        b = w[2] - a
        scores["external"] = base @ a + u @ (w[0] @ b) + v @ (w[1] @ b)
        for k, y, z in (
            ("remove", 0 * u, 0 * v),
            ("neg", -u, -v),
            ("swap", u.roll(1, 0), v.roll(1, 0)),
        ):
            scores[k] = state(proj, (base, y, z), w, "six") @ w[2]
        errors = {}
        for k, r in zip(NAMES, (2, 4, 6), strict=True):
            y = held[k] @ head
            errors[k] = [
                float(abs(y[:, :r] - logits[:, :r]).max()),
                int((y.sign() != logits.sign()).sum()),
            ]
            assert errors[k][0] < 1e-10
        new = state(proj, (base, u, correction), w, "six")
        assert torch.equal(state(proj, pack, w, "six"), held["six"])
        assert torch.equal(state(proj, (base, u, correction), w, "six"), new)
        assert float(abs(new @ head - logits).max()) < 1e-10
        err = float(abs(scores["external"] - scores["six"]).max())
        assert err < 1e-10
        grade = c.grade(
            dev,
            q,
            {k: np.repeat(y.numpy(), 3, axis=1) for k, y in scores.items()},
            "direct",
        )
        out[key] = {"scores": grade, "error": err, "protect": errors}
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    net, head = j.fit(seed, rng)
    x, _ = j.queries(rng, 1024)
    snapshot = j.forward(net, x) @ head
    proj = projections(head)
    system = net, head, p.train(rng)
    bank = train(system, rng, proj)
    items = [check(rng, system, bank, proj, p.draw(rng, 96, i)) for i in range(8)]
    assert torch.equal(j.forward(net, x) @ head, snapshot)
    return items


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
