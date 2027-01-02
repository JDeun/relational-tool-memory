"""WOODHOOPOE. Recover reliability without provenance IDs, then query only on disagreement."""

import json

import rtm_repair_memodaydory_tinkerbird as t
import torch
from rtm_repair_memodaydory_nighthawk import l
from rtm_repair_memodaydory_tinkerbird import n

SEEDS = range(33301001, 33301009)
MODES = {
    "independent": (0, 0),
    "rare": (1 / 16, 1 / 16),
    "half": (0.5, 0.5),
    "frequent": (0.875, 0.875),
    "all": (1, 1),
    "shift": (1 / 16, 0.875),
}
OLD = torch.tensor([5 / 8] + [3 / 56] * 7, dtype=n.D)
NEW = torch.tensor([13 / 16] + [3 / 112] * 7, dtype=n.D)


def observe(r, prob, g):
    h = n.rand(len(r), g)
    executed = h ^ r
    return h ^ (
        executed ^ torch.multinomial(prob, len(r), replacement=True, generator=g)
    )


def history(r, rate, g):
    values = torch.stack([observe(r, OLD, g) for _ in range(3)], 1)
    copy = torch.rand((len(r), 1), generator=g, dtype=n.D) < rate
    return torch.where(copy, values[:, :1], values)


def estimate(z):
    chance = float(OLD.pow(3).sum())
    freq = float((z == z[:, :1]).all(1).double().mean())
    return min(1.0, max(0.0, (freq - chance) / (1 - chance)))


def norm(z):
    return z / z.sum(-1, keepdim=True)


def priors(z, rate, truth):
    same = (z == z[:, :1]).all(1)[:, None]
    law = OLD[z[:, :, None] ^ n.REL]
    one = law[:, 0]
    ind = law.prod(1)

    def mix(d):
        return norm(torch.where(same, d * one + (1 - d) * ind, ind))

    return {
        "joint": mix(rate),
        "oracle": mix(truth),
        "independent": norm(ind),
        "ignore": torch.ones_like(ind) / 8,
        "first": norm(one),
        "dedup": norm(torch.where(same, one, ind)),
    }


def questions(r, u, v, g):
    count = len(r) * 2
    start = n.rand(count, g)
    tables = torch.rand((count, 3, 8), generator=g, dtype=n.D).argsort(2)
    addr = n.trace(start, tables)
    side = torch.empty_like(addr[-1]).scatter_(1, addr[-1], addr[1])
    b = torch.randint(2, side.shape, generator=g) * 2 - 1
    x = n.normal(count * 8, g).view(-1, 8, 8) + b[:, :, None] * (
        u + 1.25 * n.signbit(side)[:, :, None] * v
    )
    endpoint = addr[-1].gather(1, r.repeat_interleave(2)[:, None])
    y = b.gather(1, endpoint).view(-1, 2) > 0
    empty = torch.empty(0)
    return n.Facts(start, tables, x, empty, empty, False), y


def replay(q, p, model):
    h = p.repeat_interleave(2, 0)
    z = torch.zeros_like(h).scatter_(1, q.start[:, None] ^ n.REL, h)
    trace = [h, z]
    for i, a in enumerate(q.tables.unbind(1)):
        z = torch.zeros_like(z).scatter_(1, a, z)
        if i == 0:
            g = n.signbit(n.REL.expand_as(z))
        else:
            g = torch.zeros_like(g).scatter_(1, a, g)
        trace.extend([z, g])
    out = (z * n.terms(q.commands, g, model)).sum(1).view(-1, 2)
    return *trace, out, out > 0.5


def plan(p, vals):
    # Device-level action, before simulating any new observation.
    weights = norm(p[:, None, :] * NEW[n.REL[:, None] ^ n.REL])
    pred = (weights[:, :, None, :] * vals[:, None, :, :]).sum(-1) > 0.5
    return (pred != pred[:, :1]).any((1, 2))


def study_one(seed, kind, u, v, model):
    g = torch.Generator().manual_seed(seed)
    old, live = MODES[kind]
    rate = estimate(history(n.rand(2048, g), old, g))
    r = n.rand(1024, g)
    z = history(r, live, g)
    arms = priors(z, rate, live)
    p = arms["joint"]
    q, y = questions(r, u, v, g)
    x, gate, _ = n.encode(q)
    vals = n.terms(x, gate, model).view(-1, 2, 8)
    chosen = plan(p, vals)
    # The selected path only sees reports for the chosen devices.
    fresh = torch.empty_like(r)
    selected = p.clone()
    if chosen.any():
        fresh[chosen] = observe(r[chosen], NEW, g)
        selected[chosen] = norm(p[chosen] * NEW[fresh[chosen, None] ^ n.REL])
    before = replay(q, p, model)
    after = replay(q, selected, model)
    for prior, target in ((p, before), (selected, after)):
        assert all(
            torch.equal(a, b)
            for a, b in zip(replay(q, prior, model), target, strict=True)
        )
    direct = n.direct(q, selected.repeat_interleave(2, 0), model).view(-1, 2)
    assert torch.allclose(direct, after[-2], atol=1e-12, rtol=0) and torch.equal(
        direct > 0.5, after[-1]
    )
    # The counterfactual all-reader is evaluated only after the selected answer is frozen.
    if (~chosen).any():
        fresh[~chosen] = observe(r[~chosen], NEW, g)
    post = {k: norm(h * NEW[fresh[:, None] ^ n.REL]) for k, h in arms.items()}
    pred = {k: (v[:, None, :] * vals).sum(-1) > 0.5 for k, v in post.items()}
    pred.update(direct=direct > 0.5, skip=before[-1])
    full = replay(q, post["joint"], model)
    assert torch.equal(full[-1], after[-1]) and torch.equal(pred["joint"], after[-1])
    return {
        "seed": seed,
        "rate": rate,
        "error": abs(rate - live),
        "visits": int(chosen.sum()),
        "state_diff": int((post["joint"] != selected).any(1).sum()),
        "prob_diff": int(((after[-2] - full[-2]).abs() > 1e-12).sum()),
        "changed": int((after[-1] != before[-1]).sum()),
        "arms": {k: l.counts(after[-1], w, y) for k, w in pred.items()},
    }


def wiring(seed):
    g = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(n.normal(2, g).T).Q.T
    model = t.fit(n.general(4096, u, g), *n.generate(2048, u, v, "standard", g), g)
    return {
        "seed": seed,
        "test": {
            mode: study_one(seed + 10000 * (i + 1), mode, u, v, model)
            for i, mode in enumerate(MODES)
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for mode in MODES:
        v = [w["test"][mode] for w in wires]
        row = {
            k: sum(z[k] for z in v)
            for k in ("visits", "state_diff", "prob_diff", "changed")
        }
        row["error"] = sum(z["error"] for z in v) / len(v)
        row["arms"] = l.reduce([z["arms"] for z in v])
        test[mode] = row
    checks = {
        mode: l.wins(test[mode]["arms"], a)
        for mode, a in (
            ("half", "independent"),
            ("frequent", "independent"),
            ("rare", "dedup"),
        )
    }
    checks["saved"] = all(
        test[k]["visits"] <= 0.9 * 1024 * len(wires) for k in ("independent", "rare")
    )
    checks["rates"] = all(v["error"] < 0.05 for k, v in test.items() if k != "shift")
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
