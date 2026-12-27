"""TITMOUSE. Retain the projections least likely to be invalidated."""

import json

import rtm_repair_memodaydory_mountainstar as h
import torch
from rtm_repair_memodaydory_mountainstar import D, m, s

SEEDS = range(28701001, 28701009)
CASES = {
    "side": (0.0, 0, "usual"),
    "mixed": (0.5, 0, "usual"),
    "core": (1.0, 0, "usual"),
    "rotated": (0.5, 1, "usual"),
    "reverse": (0.5, 0, "reverse"),
}


def extra_axes(axes):
    noise = torch.randn(8, 2, dtype=D)
    return torch.linalg.qr(torch.cat((axes.T, noise), 1))[0].T[3:]


def corrupt(d, u, z, seed, fraction):
    g = torch.Generator().manual_seed(seed)
    i, j, k = torch.rand(3, len(d.x), generator=g, dtype=D)
    edit = (i > 0.5).long()
    change = 3 * m.sign(j)[:, None] * torch.where(k[:, None] < fraction, u, z)
    x = d.x.clone()
    x[torch.arange(len(x)), edit] += change
    return d._replace(x=x), edit


def axis(delta, u):
    z = delta - (delta @ u)[:, None] * u
    return torch.linalg.eigh(z.T @ z)[1][:, -1]


def feats(d, p, z):
    proj = h.project(d.x, p.axes)
    core = proj[:, :, 0]
    side = d.x @ z
    e = d.x.square().sum(-1)
    w = m.initial(p.law)[0].sum(-1)[(d.n > 0).sum(-1)]
    w = w / w.sum(-1, keepdim=True)
    # A large core projection can be innocent if the opposite command explains it.
    extra = proj[:, :, 1:].flip(1)
    signed = (w[:, None, :2] * m.C[:2] * extra).sum(-1) * d.o[:, None]
    return torch.stack(
        (
            e,
            core.abs(),
            core.square(),
            side.abs(),
            side.square(),
            (core - signed).abs(),
            core * signed,
            proj[:, :, 1:].square().sum(-1),
        ),
        dim=-1,
    )


def fit(x, edit):
    # A single ranking function forces exchange symmetry across the two commands.
    a = x[:, 1] - x[:, 0]
    beta = torch.zeros(a.shape[1], dtype=D)
    for _ in range(12):
        q = (a @ beta).sigmoid()
        grad = (q - edit) @ a + beta
        hess = a.T @ ((q * (1 - q))[:, None] * a) + torch.eye(len(beta), dtype=D)
        beta -= torch.linalg.solve(hess, grad)
    return beta


def posterior(d, p, z):
    w = m.initial(p.law)[0].sum(-1)[(d.n > 0).sum(-1)]
    offsets = 3 * torch.stack((p.axes[0], -p.axes[0], z, -z))
    scores = []
    for i in range(2):
        x = d.x[:, None].expand(-1, 4, -1, -1).clone()
        x[:, :, i] -= offsets
        proj = h.project(x.flatten(0, 1), p.axes)
        state = h.hidden(proj, d.o.repeat_interleave(4))
        den, _ = h.components(state, torch.zeros(len(state), dtype=D))
        mass = (den.view(-1, 4, 3) * w[:, None]).sum(-1)
        ll = mass.log() - 0.5 * x.square().sum((-1, -2))
        scores.append(torch.logsumexp(ll, 1))
    return torch.stack(scores, 1)


def retained(d, p, z, beta):
    x = feats(d, p, z)
    value = x @ beta
    direct = (x[:, 1] - x[:, 0]) @ beta
    assert torch.allclose(value[:, 1] - value[:, 0], direct, rtol=0, atol=1e-10)
    return {
        "left": torch.zeros(len(x), dtype=torch.long),
        "length": x[:, :, 0].argmin(-1),
        "abs": x[:, :, 1].argmin(-1),
        "both": (x[:, :, 2] + x[:, :, 4]).argmin(-1),
        "logistic": value.argmin(-1),
        "expanded": (direct < 0).long(),
        "likelihood": posterior(d, p, z).argmin(-1),
    }


def update(saved, slot, edit, changed, read, p):
    row = torch.arange(len(slot))
    hit = slot != edit
    other = saved.clone()
    miss = row[~hit]
    if len(miss):
        other[miss] = h.project(read(miss, 1 - edit[miss]), p.axes)
    proj = torch.empty(len(slot), 2, 3, dtype=D)
    proj[row, edit] = h.project(changed, p.axes)
    proj[row, 1 - edit] = other
    return proj, len(miss)


def state(proj, d, p):
    h0 = h.hidden(proj, d.o)
    r = m.route(d, p.law)
    w = m.initial(p.law)[0].sum(-1)[(d.n > 0).sum(-1)]
    den, num = h.components(h0, r)
    mix = den * w
    prob = m.marginal((den, num), w)
    return proj, h0, mix / mix.sum(-1, keepdim=True), prob


def restore(bad, d, edit, p, slot):
    n = len(edit)
    row = torch.arange(n)
    dirty = h.project(bad.x, p.axes)
    clean = h.project(d.x, p.axes)
    before = state(dirty, bad, p)
    after = state(clean, d, p)
    saved = dirty[row, slot].clone()
    calls = []

    def read(i, j):
        assert torch.all(edit[i] != j)
        calls.append(len(i))
        return bad.x[i, j]

    err = 0.0
    for raw, ref in ((d.x, after), (bad.x, before), (d.x, after)):
        proj, reads = update(saved, slot, edit, raw[row, edit], read, p)
        got = state(proj, d, p)
        err = max(
            err, *[float((u - v).abs().max()) for u, v in zip(ref, got, strict=True)]
        )
        assert err < 1e-9 and torch.equal(ref[-1] > 0.5, got[-1] > 0.5)
        saved = proj[row, slot].clone()
    assert sum(calls) == 3 * reads
    return {
        "misses": reads,
        "triples": n + reads,
        "max_error": err,
        "answers": int(((before[-1] > 0.5) != (after[-1] > 0.5)).sum()),
        "scores": int(((before[-1] - after[-1]).abs() > 1e-10).sum()),
    }


def wiring(seed):
    axes, _, p = h.prepare(seed)
    extra = extra_axes(axes)
    raw = h.trial(seed + 3000, 8192, axes, h.LAWS["usual"])[0]
    bad, edit = corrupt(raw, axes[0], extra[0], seed + 4000, 0.5)
    z = axis((bad.x - raw.x).sum(1), p.axes[0])
    beta = fit(feats(bad, p, z), edit)
    rows = {}
    for j, (k, (frac, alt, name)) in enumerate(CASES.items()):
        d = h.trial(seed + 10000 + 1000 * j, 1024, axes, h.LAWS[name])[0]
        bad, edit = corrupt(d, axes[0], extra[alt], seed + 10100 + 1000 * j, frac)
        slots = retained(bad, p, z, beta)
        assert torch.equal(slots["expanded"], slots["logistic"])
        stats = s.grade(
            {key: slot.reshape(-1, 2) for key, slot in slots.items()},
            {},
            (1 - edit).reshape(-1, 2),
            0.0,
            "logistic",
        )
        traces = {key: restore(bad, d, edit, p, slot) for key, slot in slots.items()}
        for key, out in traces.items():
            assert out["misses"] + stats["arms"][key]["correct"] == len(edit)
        rows[k] = {**stats, "traces": traces}
    return {
        "seed": seed,
        "alignment": float((extra[0] @ z).abs()),
        "weights": beta.tolist(),
        "rows": rows,
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in CASES:
        rows = [z["rows"][k] for z in wires]
        test[k] = {
            **s.summary(rows, "logistic"),
            "traces": m.b.total([r["traces"] for r in rows]),
        }
    wins = {
        k: all(
            min(
                r["arms"][k]["single"][u]
                for u in ("min_leave_tool", "min_leave_wiring")
            )
            > 0
            for r in test.values()
        )
        for k in test["mixed"]["arms"]
        if k != "logistic"
    }
    return {
        "wires": wires,
        "test": test,
        "beats": wins,
        "passes": all(wins.values()),
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
