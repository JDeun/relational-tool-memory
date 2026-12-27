"""YELLOWBILL. Two live, randomized input offsets under a fixed audit budget."""

import json
import math

import rtm_repair_memodaydory_monkbird as m
import torch
from rtm_repair_memodaydory_monkbird import l, n

SEEDS = range(34301001, 34301009)
MODES = {
    "base": (0.625, 0.25),
    "copy": (0.625, 1.0),
    "perfect": (1.0, 0.125),
    "rare": (0.875, 0.875),
    "aware": (0.625, 1.0),
    "shared": (0.625, 1.0),
}


def corrected(x, offsets, raw):
    a, b = raw.T != x

    def mean(z):
        return float(z.double().mean())

    live = [
        min(1.0, mean(v) * num / denom)
        for v, num, denom in [(a, 8, 7), (b, 8, 7), (a & b, 64, 49)]
    ]
    y, z = (raw ^ offsets).T

    def gain(left, right):
        return (8 * m.eq(left, right) - 1) / 7

    s, v, t = [
        gain(i, j) / max(0.02, k)
        for (i, j), k in zip([(x, y), (x, z), (y, z)], live, strict=True)
    ]
    if min(live + [t]) <= 0.02 or s <= 0 or v <= 0:
        return 0.625, live, True
    return m.clip((1 + 7 * math.sqrt(s * v / t)) / 8, 0.125), live, False


def responses(r, x, g, mode):
    mask = torch.randint(16, (len(x),), generator=g)
    first = (mask >= 3) & (mask < 4) | (mask >= 6)
    second = mask >= 4
    fresh = torch.stack((first, second), 1)
    offsets = torch.randint(8, (len(x), 2), generator=g)
    if mode == "shared":
        draw = torch.randint(16, (len(x),), generator=g)
        code = torch.randint(1, 8, (len(x),), generator=g)
        errors = torch.stack((code * (draw >= 13), code * (draw >= 12)), 1)
    else:
        errors = torch.stack(
            [
                torch.multinomial(m.law(q), len(x), replacement=True, generator=g)
                for q in (0.8125, 0.75)
            ],
            1,
        )
    executed = r[:, None] ^ offsets ^ errors
    fake = x[:, None] ^ offsets if mode == "aware" else x[:, None]
    raw = torch.where(fresh, executed, fake)
    baseline = torch.where(first, r ^ errors[:, 0], x)
    return offsets, raw, baseline


def calibrate(g, name):
    p, d = MODES[name]
    r = n.rand(4096, g)
    z = m.history(r, p, d, g)
    first = z[:256, 0]
    off, raw, ctrl = responses(r[:256], first, g, name)
    paired, live, blocked = corrected(first, off, raw)
    qt, ct = m.control(g, 256, 0.8125, 0.0)
    baseline = m.infer(z, m.eq(first, ctrl), qt, ct)
    disagree = int((z[:, 0] != z[:, 1]).sum())
    pair = m.from_p(paired, z)
    types = m.patterns(z)
    return {
        "adaptive": types if disagree >= 96 else pair,
        "pair": pair,
        "control": baseline,
        "types": types,
        "oracle": (p, d),
    }, {
        "measure": disagree < 96,
        "fallback": blocked,
        "live": live,
        "eligible": disagree,
    }


def wiring(seed):
    model = m.fit(seed)
    test = {}
    for i, name in enumerate(MODES):
        s = seed + 10000 * (i + 1)
        g = torch.Generator().manual_seed(s)
        test[name] = m.row(s, name, MODES[name], *calibrate(g, name), "adaptive", model)
    return {"seed": seed, "test": test}


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {k: m.summary([w["test"][k] for w in wires]) for k in MODES}
    for k, v in test.items():
        for key in ("measure", "fallback"):
            v[key] = sum(w["test"][k]["detail"][key] for w in wires)
    checks = {
        k: l.wins(test[k]["arms"], a)
        for k, a in (("copy", "control"), ("perfect", "types"))
    }
    checks["error"] = all(
        v["mae"]["adaptive"][0] < 0.10
        for k, v in test.items()
        if k not in ("aware", "shared")
    )
    return {
        "test": test,
        "wires": wires,
        "checks": checks,
        "passed": all(checks.values()),
        "restored": True,
        "candidate": all(l.wins(z["arms"], "direct") for z in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
