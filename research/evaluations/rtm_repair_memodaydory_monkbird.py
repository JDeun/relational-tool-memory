"""MONKBIRD. Fixed-size random and disagreement audits on a new calibration population."""

import json
import math

import torch
from rtm_repair_memodaydory_woollyneck import h, l, n, t

SEEDS = range(34101001, 34101009)
MODES = {
    "base": (0.625, 0.25, 0.8125, 0.25),
    "copy": (0.625, 1.0, 0.8125, 0.25),
    "perfect": (1.0, 0.0625, 0.8125, 0.25),
    "mixed": (0.8125, 0.5, 0.8125, 0.25),
    "weak": (0.625, 0.25, 0.625, 0.25),
    "shift": (0.625, 1.0, 0.8125, 11 / 18),
}


def law(p):
    return torch.tensor([p] + [(1 - p) / 7] * 7, dtype=n.D)


def clip(p, lo=0.0, hi=1.0):
    return min(hi, max(lo, float(p)))


def eq(a, b):
    return float((a == b).double().mean())


def rand(nrow, g):
    return torch.rand(nrow, generator=g, dtype=n.D)


def history(r, p, d, g):
    z = torch.stack([h.observe(r, law(p), g) for _ in range(3)], 1)
    return torch.where(rand((len(r), 1), g) < d, z[:, :1], z)


def execute(r, first, q, c, g):
    raw = h.observe(r, law(q), g)
    return torch.where(rand((len(r),), g) < c, first, raw)


def control(g, size, q, c):
    k = n.rand(size, g)
    decoy = k ^ 1
    y = execute(k, decoy, q, c, g)
    return correct_channel(k, decoy, y)


def correct_channel(k, x, y):
    good = eq(k, y)
    miss = float(((k != y) & (x != y)).double().mean())
    fresh = clip(good + 7 * miss / 6, 0.01)
    return clip(good / fresh, 0.15), 1 - fresh


def from_p(p, z):
    p = clip(p, 0.125, 1 - 1e-6)
    diff = 1 - eq(z[:, 0], z[:, 1])
    d = 1 - diff / (1 - p * p - (1 - p) ** 2 / 7)
    return p, clip(d)


def infer(z, obs, q, c, condition=False):
    corrected = (obs - c) / max(0.01, 1 - c)
    e = (1 - q) / 7
    p = (corrected - e) / max(0.001, q - e)
    if condition:
        rate = clip(p, 0.125, 0.5)
        p = 6 * rate / (7 - 8 * rate)
    return from_p(p, z)


def patterns(z):
    count = (
        (z[:, 0] == z[:, 1]).long()
        + (z[:, 0] == z[:, 2]).long()
        + (z[:, 1] == z[:, 2]).long()
    )
    b = eq(count, 1)
    c = eq(count, 0)
    if b + c == 0:
        return 0.625, 1.0
    a = b / (2 * b + 3 * c)
    k = 5 + 56 * a
    return from_p((k + math.sqrt(max(0.0, k * k - 192 * (6 - 42 * a)))) / 96, z)


def calibrate(mode, g):
    p, d, q, c = MODES[mode]
    qt, ct = control(g, 256, q, c if mode != "shift" else 0.0)
    r = n.rand(4096, g)
    z = history(r, p, d, g)
    order = torch.randperm(len(r), generator=g)
    random = order[:256]
    disagree = order[z[order, 0] != z[order, 1]]
    # With too few disagreements the plan switches to the random sample before auditing.
    ok = len(disagree) >= 256
    choice = disagree[:256] if ok else random
    # Coupled potential outcomes. Only one 256-row sample reaches each estimator.
    y = execute(r, z[:, 0], q, c, g)
    match = eq(y[random], z[random, 0])
    selected = eq(y[choice], z[choice, 0])
    methods = {
        "random": infer(z, match, qt, ct),
        "selected": infer(z, selected, qt, ct),
        "corrected": infer(z, selected, qt, ct, ok),
        "honest": infer(z, match, qt, 0),
        "types": patterns(z),
        "oracle": (p, d),
    }
    return methods, {"q": qt, "c": ct, "eligible": len(disagree), "fallback": not ok}


def posterior(z, p, d):
    w = law(clip(p, 0.125, 1 - 1e-6))[z[:, :, None] ^ n.REL]
    ind = w.prod(1)
    same = (z == z[:, :1]).all(1)
    # On disagreements copying is impossible; use the continuous limiting solution at d=1.
    return h.norm(torch.where(same[:, None], (1 - d) * ind + d * w[:, 0], ind))


def fit(seed):
    g = torch.Generator().manual_seed(seed)
    u, v = torch.linalg.qr(n.normal(2, g).T).Q.T
    model = t.fit(n.general(4096, u, g), *n.generate(2048, u, v, "standard", g), g)
    return u, v, model


def assess(g, u, v, model, p, d, arms, main):
    r = n.rand(1024, g)
    z = history(r, p, d, g)
    q, y = h.questions(r, u, v, g)
    ext = h.observe(r, h.NEW, g)
    prior = {k: posterior(z, *v) for k, v in arms.items()}
    post = {k: h.norm(w * h.NEW[ext[:, None] ^ n.REL]) for k, w in prior.items()}
    original = h.replay(q, prior[main], model)
    new = h.replay(q, post[main], model)
    for w, ref in ((prior[main], original), (post[main], new)):
        assert all(
            torch.equal(a, b) for a, b in zip(h.replay(q, w, model), ref, strict=True)
        )
    x, gates, _ = n.encode(q)
    outputs = n.terms(x, gates, model).view(-1, 2, 8)
    scores = {k: (v[:, None, :] * outputs).sum(2) for k, v in post.items()}
    scores["direct"] = n.direct(q, post[main].repeat_interleave(2, 0), model).view(
        -1, 2
    )
    for k in (main, "direct"):
        assert torch.allclose(scores[k], new[-2], rtol=0, atol=1e-12)
        assert torch.equal(scores[k] > 0.5, new[-1])
    return {
        "arms": {k: l.counts(new[-1], a > 0.5, y) for k, a in scores.items()},
        "changed": int((new[-1] != original[-1]).sum()),
    }


def row(seed, name, params, methods, detail, main, model):
    p, d = params[:2]
    g = torch.Generator().manual_seed(seed + 1000)
    info = assess(g, *model, p, d, methods, main)
    return {
        **info,
        "seed": seed,
        "estimates": methods,
        "detail": detail,
        "errors": {k: [abs(z[0] - p), abs(z[1] - d)] for k, z in methods.items()},
    }


def wiring(seed):
    model = fit(seed)
    test = {}
    for i, name in enumerate(MODES):
        s = seed + 10000 * (i + 1)
        g = torch.Generator().manual_seed(s)
        test[name] = row(s, name, MODES[name], *calibrate(name, g), "random", model)
    return {"seed": seed, "test": test}


def summary(group):
    return {
        "arms": l.reduce([z["arms"] for z in group]),
        "changed": sum(z["changed"] for z in group),
        "mae": {
            k: [sum(z["errors"][k][i] for z in group) / len(group) for i in (0, 1)]
            for k in group[0]["errors"]
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {k: summary([w["test"][k] for w in wires]) for k in MODES}
    gates = {
        k: l.wins(test[k]["arms"], a)
        for k, a in (("base", "selected"), ("mixed", "selected"), ("perfect", "types"))
    }
    gates["p"] = all(
        v["mae"]["random"][0] < 0.1 for k, v in test.items() if k != "shift"
    )
    return {
        "test": test,
        "wires": wires,
        "checks": gates,
        "passed": all(gates.values()),
        "restored": True,
        "candidate": all(l.wins(z["arms"], "direct") for z in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
