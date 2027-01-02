"""PARROTFINCH. Intervene on one input and detect failures of a compact belief."""

import json
from fractions import Fraction as F
from functools import cache

import rtm_repair_memodaydory_leaftosser as l
import rtm_repair_memodaydory_shearbill as exact
import torch

D = torch.float64
SEEDS = range(35301001, 35301009)
MODES = ("base", "common", "aware", "early", "shared", "independent", "weak", "blind")
COND = {
    "independent": (0.75, 1.0, 0.0),
    "weak": (0.25, -1.0, 0.75),
    "blind": (0.0, 0.5, 0.25),
}
FLAGS = {
    "common": {"common": F(1, 4)},
    "aware": {"aware": True},
    "early": {"early": True},
    "shared": {"shared": F(1, 2)},
}
OBS = torch.tensor(exact.OBS, dtype=D)


def sign(shape, rng):
    return 2 * torch.randint(2, shape, generator=rng).double() - 1


def uniform(shape, rng):
    return torch.rand(shape, dtype=D, generator=rng)


@cache
def theory(mode):
    params = COND.get(mode, (0.5, -0.5, 0.5))
    pmf = exact.law(*map(F, params), **FLAGS.get(mode, {}))
    _, means = exact.collapse(pmf)
    return torch.tensor([float(means.get(r, 0)) for r in exact.OBS], dtype=D)


def generate(mode, count, rng, balanced=False):
    a, b, d = COND.get(mode, (0.5, -0.5, 0.5))
    side = sign((count,), rng)
    flip = torch.where(uniform((count,), rng) < (1 + b) / 2, 1.0, -1.0).double()
    copy = uniform((count,), rng) < d
    error = torch.where(uniform((count, 3), rng) < (1 + a) / 2, 1.0, -1.0).double()
    shared = copy.clone()
    if mode == "shared":
        shared |= uniform((count,), rng) < 0.5
    error[shared] = error[shared, :1].expand(-1, 3)
    h = torch.ones_like(side)
    if mode == "common":
        h[uniform((count,), rng) < 0.25] = -1
    raw = error * (side * h)[:, None]
    raw[:, 0] *= flip
    if mode == "early":
        raw[copy, 1:] *= flip[copy, None]
    s = torch.ones_like(side)
    if balanced:
        s[torch.randperm(count, generator=rng)[: count // 2]] = -1
    reports = raw.clone()
    mask = ~copy if mode != "aware" else torch.ones_like(copy)
    reports[mask, 2] *= s[mask]
    return side, s, reports, raw


def index(r):
    return (r[:, 0] > 0).long() * 4 + (r[:, 1] > 0).long() * 2 + (r[:, 2] > 0).long()


def groups(r):
    return (r[:, 0] * r[:, 1] > 0).long() * 2 + (r[:, 0] * r[:, 2] > 0).long()


def empirical(side, r):
    i = groups(r)
    cnt = torch.bincount(i, minlength=4)
    tot = torch.bincount(i, weights=side * r[:, 0], minlength=4)
    return OBS[:, 0] * tot[groups(OBS)] / (cnt[groups(OBS)] + 2)


def fit(history, cal):
    x, y, z = history.T
    m = float((y * z).mean().clamp(0.01, 0.99))
    b = float(((x * (y + z)).mean() / (2 * m)).clamp(-1, 1))
    side, s, r, raw = cal
    a = float((side * r[:, 1]).mean())
    discrepancy = abs(float((side * r[:, 0]).mean()) - a * b)
    use = discrepancy > 0.2
    normal = s == 1
    tab = empirical(side[normal], r[normal])
    all_tab = empirical(side, raw)
    x, y, z = OBS.T
    mass = 1 + m * (y * z + b * x * (y + z))
    gap = a * (b * x + y + z + b * m * x * y * z)
    compact = (gap / mass).clamp(-1, 1)
    plus = (
        1
        + m * y * z
        + b * m * x * y
        + b * m * x * z
        + a * b * x
        + a * y
        + a * z
        + a * b * m * x * y * z
    )
    minus = (
        1
        + m * y * z
        + b * m * x * y
        + b * m * x * z
        - a * b * x
        - a * y
        - a * z
        - a * b * m * x * y * z
    )
    direct = ((plus - minus) / (plus + minus)).clamp(-1, 1)
    assert torch.allclose(compact, direct, atol=1e-12, rtol=0)
    return {
        "policy": tab if use else compact,
        "compact": compact,
        "table": tab,
        "all_table": all_tab,
        "direct": tab if use else direct,
        "majority": OBS.sum(1).sign() / 2,
        "off": x * 0,
        "inverted": -tab if use else -compact,
    }, {
        "use": int(use),
        "m": m,
        "a": a,
        "b": b,
        "test": discrepancy,
        "d": float((r[:, 1] * r[:, 2]).mean()),
    }


def calibration(mode, rng):
    hist = generate(mode, 4096, rng)[2]
    return fit(hist, generate(mode, 256, rng, True))


def trial(mode, rng):
    rules, info = calibration(mode, rng)
    rules["oracle"] = theory(mode)
    g, _, r, _ = generate(mode, 1024, rng)
    f = sign((len(g), 2), rng)
    t = f + torch.randn(f.shape, dtype=D, generator=rng)
    z = 4 * f * g[:, None] + 2 * torch.randn(f.shape, dtype=D, generator=rng)
    dirty = r.clone()
    dirty[:, 0] *= -1

    def evaluate(obs, rule):
        lam = rule[index(obs)]
        s = t.tanh() + lam[:, None] * z.tanh()
        return lam, s, s > 0

    out = {k: evaluate(r, rule) for k, rule in rules.items()}
    target = out["policy"]
    wrong = evaluate(dirty, rules["policy"])
    assert torch.equal(target[-1], out["direct"][-1])
    for rec, prior in ((r, target), (dirty, wrong), (r, target)):
        assert all(
            torch.equal(v, w)
            for v, w in zip(evaluate(rec, rules["policy"]), prior, strict=True)
        )
    out["wrong"] = wrong
    return {
        "diagnostics": info,
        "changed": int((target[-1] != wrong[-1]).sum()),
        "mae": {
            k: float((v[0] - out["oracle"][0]).abs().mean()) for k, v in out.items()
        },
        "arms": {k: l.counts(target[-1], v[-1], f > 0) for k, v in out.items()},
    }


def wiring(seed):
    rng = torch.Generator().manual_seed(seed)
    return {"seed": seed, "test": {mode: trial(mode, rng) for mode in MODES}}


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for mode in MODES:
        rows = [w["test"][mode] for w in wires]
        test[mode] = {
            "arms": l.reduce([v["arms"] for v in rows]),
            "switch": sum(v["diagnostics"]["use"] for v in rows),
            "mae": {
                k: sum(r["mae"][k] for r in rows) / len(rows) for k in rows[0]["mae"]
            },
            "changed": sum(r["changed"] for r in rows),
        }
    return {
        "test": test,
        "wires": wires,
        "restored": True,
        "passed": l.wins(test["base"]["arms"], "majority")
        and l.wins(test["early"]["arms"], "compact"),
        "candidate": all(l.wins(v["arms"], "direct") for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
