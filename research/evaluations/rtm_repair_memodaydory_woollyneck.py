"""WOOLLYNECK. Past-only detection of a change in duplicate rates."""

import json

import rtm_repair_memodaydory_woodhoopoe as h
import torch
from rtm_repair_memodaydory_woodhoopoe import l, n, t

SEEDS = range(33501001, 33501009)
A, B = 0.0625, 0.875
MODES = {
    "low": (A, A, A),
    "high": (B, B, B),
    "jump": (A, B, B),
    "fall": (B, A, A),
    "middle": (A, A, B),
    "quality": (A, A, A),
}


def rates(before, z):
    chance = float(h.OLD.pow(3).sum())

    def inv(value):
        return ((value - chance) / (1 - chance)).clamp(0, 1)

    history = torch.cat((before, z))
    marker = (history == history[:, :1]).all(1).double()
    prefix = torch.cat((torch.zeros(1, dtype=n.D), marker.cumsum(0)))
    idx = torch.arange(len(before), len(before) + len(z))
    prior = marker[: len(before)].mean()
    tail = (prefix[idx] - prefix[idx - 64]) / 64
    local = (tail - prior).abs() > 0.2
    return {
        "joint": inv(torch.where(local, tail, prior)),
        "prior": inv(prior).expand(len(z)),
        "rolling": inv(tail),
        "running": inv(prefix[idx] / idx),
    }, local


def study_one(seed, kind, u, v, model):
    g = torch.Generator().manual_seed(seed)
    old, first, last = MODES[kind]
    log = h.history(n.rand(2048, g), old, g)
    r = n.rand(1024, g)
    z = torch.cat([h.history(r[:512], first, g), h.history(r[512:], last, g)])
    if kind == "quality":
        z = r[:, None].expand(-1, 3)
    est, local = rates(log, z)
    arms = {k: h.priors(z, d[:, None], first)["joint"] for k, d in est.items()}
    orig = h.priors(z, 0.0, first)
    arms.update({k: orig[k] for k in ("independent", "ignore", "dedup")})
    p = arms["joint"]
    q, y = h.questions(r, u, v, g)
    x, gate, _ = n.encode(q)
    vals = n.terms(x, gate, model).view(-1, 2, 8)
    plans = {k: h.plan(d, vals) for k, d in arms.items()}
    chosen = plans["joint"]
    fresh = torch.empty_like(r)
    selected = p.clone()
    if chosen.any():
        fresh[chosen] = h.observe(r[chosen], h.NEW, g)
        selected[chosen] = h.norm(p[chosen] * h.NEW[fresh[chosen, None] ^ n.REL])
    before = h.replay(q, p, model)
    after = h.replay(q, selected, model)
    for prior, target in ((p, before), (selected, after)):
        assert all(
            torch.equal(a, b)
            for a, b in zip(h.replay(q, prior, model), target, strict=True)
        )
    direct = n.direct(q, selected.repeat_interleave(2, 0), model).view(-1, 2)
    assert torch.allclose(direct, after[-2], atol=1e-12, rtol=0) and torch.equal(
        direct > 0.5, after[-1]
    )
    if (~chosen).any():
        fresh[~chosen] = h.observe(r[~chosen], h.NEW, g)
    post = {k: h.norm(vv * h.NEW[fresh[:, None] ^ n.REL]) for k, vv in arms.items()}
    pred = {k: (vv[:, None, :] * vals).sum(-1) > 0.5 for k, vv in post.items()}
    for name, m in plans.items():
        passive = (arms[name][:, None, :] * vals).sum(-1) > 0.5
        assert torch.equal(passive[~m], pred[name][~m])
    pred["direct"] = direct > 0.5
    assert torch.equal(pred["joint"], after[-1])
    start = 512 if kind == "middle" else 0
    parts = {}
    for key, sl in (
        ("initial", slice(start, start + 64)),
        ("later", slice(start + 64, None)),
        ("total", slice(None)),
    ):
        truth = torch.tensor([first] * 512 + [last] * 512, dtype=n.D)
        parts[key] = {
            "n": len(z[sl]),
            "local": int(local[sl].sum()),
            "visits": {k: int(w[sl].sum()) for k, w in plans.items()},
            "error": {
                k: float((w[sl] - truth[sl]).abs().mean()) for k, w in est.items()
            },
        }
    return {
        "seed": seed,
        "parts": parts,
        "arms": {k: l.counts(after[-1], w, y) for k, w in pred.items()},
    }


def wiring(seed):
    g = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(n.normal(2, g).T).Q.T
    model = t.fit(n.general(4096, u, g), *n.generate(2048, u, v, "standard", g), g)
    return {
        "seed": seed,
        "test": {
            key: study_one(seed + 10000 * (i + 1), key, u, v, model)
            for i, key in enumerate(MODES)
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for mode in MODES:
        rows = [w["test"][mode] for w in wires]
        summary = {}
        for key in ("initial", "later", "total"):
            seq = [v["parts"][key] for v in rows]
            info = {k: sum(v[k] for v in seq) for k in ("n", "local")}
            for field in ("visits", "error"):
                info[field] = {
                    k: sum(v[field][k] for v in seq)
                    / (1 if field == "visits" else len(rows))
                    for k in seq[0][field]
                }
            summary[key] = info
        test[mode] = {"parts": summary, "arms": l.reduce([r["arms"] for r in rows])}
    checks = {k: l.wins(test[k]["arms"], "prior") for k in ("jump", "fall", "middle")}
    for k in ("low", "high"):
        a = test[k]["arms"]["prior"]["single"]
        checks[k] = a["delta"] >= -0.005 * a["n"]
    return {
        "test": test,
        "wires": wires,
        "checks": checks,
        "passed": all(checks.values()),
        "restored": True,
        "candidate": all(l.wins(v["arms"], "direct") for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
