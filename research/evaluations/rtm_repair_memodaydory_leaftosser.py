"""LEAFTOSSER. Instrument calibration and stratum-specific estimates under drift."""

import json

import torch

SEEDS = range(32101001, 32101009)
D = torch.float64
C = torch.tensor([1.0, -1.0, 0.0], dtype=D)
UNIFORM = torch.ones_like(C) / 3
PLUS = torch.tensor([1.0, 0.0, 0.0], dtype=D)
MINUS = PLUS.roll(1)
MODES = ("obey", "report", "failure", "selection", "shift")
P = (1 + 5 * torch.eye(3, dtype=D)) / 8


def draw(p, n, g):
    return torch.multinomial(p, n, replacement=True, generator=g)


def sign(mean, g):
    return (
        2.0 * (torch.rand(mean.shape, dtype=D, generator=g) < (1 + mean) / 2).double()
        - 1
    )


def sample(idx, g, flip=False, defect=False):
    c = C[idx]
    j = sign(c / 2, g)
    b = torch.where(
        (c == 0) & (torch.rand(c.shape, dtype=D, generator=g) < 0.25), j, sign(c / 2, g)
    )
    l = sign(c * 0.75, g)
    return (
        torch.stack((j, b, -l if flip else l), 1)
        * (-1 if flip else 1)
        * (-1 if defect else 1)
    )


def hist(meter, i):
    code = 2 * (meter[:, 0] > 0).long() + (meter[:, i] > 0).long()
    return torch.bincount(code, minlength=4).double() / len(code)


def estimate(controls, groups, i, ratio):
    matrix = torch.stack([hist(row, i) for row in controls], 1)
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    if float(s[-1]) < 0.10:
        return UNIFORM, True

    def fit(z):
        a = (vh.T @ ((u.T @ hist(z, i)) / s)).clamp_min(0)
        return a / a.sum()

    return sum(
        weight * fit(group) for weight, group in zip(ratio, groups, strict=True)
    ), False


def models(mode, g):
    plus = sign(torch.full((1024,), 0.5, dtype=D), g)
    flip = mode == "report"
    controls = [sample(torch.full((512,), i), g, flip) for i in range(3)]
    a, b = {"selection": (0, 1), "obey": (1, 1), "failure": (2, 2)}.get(mode, (0, 0))
    groups = [
        sample(draw(P[i], n, g), g, flip, mode == "shift")
        for i, n in [(a, 512), (b, 1536)]
    ]
    joint = torch.cat(groups)
    arms = {
        "always": MINUS,
        "never": PLUS,
        "uniform": UNIFORM,
        "threshold": MINUS if plus.mean() - joint[:, 0].mean() >= 0.125 else PLUS,
    }
    blocked = {}
    for name, i, rows, weights in (
        ("joint", 2, groups, [0.75, 0.25]),
        ("pooled", 2, [joint], [1]),
        ("same", 1, groups, [0.75, 0.25]),
    ):
        arms[name], blocked[name] = estimate(controls, rows, i, weights)
    return arms, blocked, 0.75 * P[a] + 0.25 * P[b]


def predict(p, obs, signs):
    weights = (2 + obs[:, None] * C) * p
    weights = weights / weights.sum(-1, keepdim=True)
    score = (weights[:, None, :] * signs).sum(-1)
    return weights, score, score > 1e-12


def expanded(p, obs, signs):
    terms = [p[i] * (2 + c * obs) for i, c in enumerate((1, -1, 0))]
    return (
        sum(v[:, None] * signs[:, :, i] for i, v in enumerate(terms))
        / sum(terms)[:, None]
    )


def counts(pred, ref, y):
    def row(a, b):
        return {
            "n": a.numel(),
            "correct": int(a.sum()),
            "gain": int((a & ~b).sum()),
            "lost": int((b & ~a).sum()),
            "delta": int(a.sum() - b.sum()),
        }

    good = pred == y
    other = ref == y
    rows = {"single": row(good, other), "pair": row(good.all(1), other.all(1))}
    for name, z in (
        ("single", good.long().sum(1) - other.long().sum(1)),
        ("pair", good.all(1).long() - other.all(1).long()),
    ):
        rows[name]["max_device"] = int(z.max())
    return rows


def reduce(rows):
    out = {}
    for name in rows[0]:
        out[name] = {}
        for k in ("single", "pair"):
            seq = [r[name][k] for r in rows]
            s = {
                a: sum(z[a] for z in seq)
                for a in ("n", "correct", "gain", "lost", "delta")
            }
            s["except_tool"] = s["delta"] - max(z["delta"] for z in seq)
            s["except_device"] = s["delta"] - max(z["max_device"] for z in seq)
            s["wins"] = min(s["delta"], s["except_tool"], s["except_device"]) > 0
            assert s["gain"] - s["lost"] == s["delta"]
            out[name][k] = s
    return out


def wins(arms, name):
    return all(v["wins"] for v in arms[name].values())


def episode(mode, seed):
    g = torch.Generator().manual_seed(seed)
    arms, blocked, truth = models(mode, g)
    ix = draw(truth, 1024, g)
    x = sign(torch.zeros((1024, 2, 3), dtype=D), g)
    obs = sign(C[ix] / 2, g)
    y = x[torch.arange(len(x)), :, ix] > 0
    p = arms["joint"]
    clean = predict(p, obs, x)
    bad = predict(p, -obs, x)
    for v, ref in ((obs, clean), (-obs, bad), (obs, clean)):
        assert all(
            torch.equal(a, b) for a, b in zip(predict(p, v, x), ref, strict=True)
        )
        direct = expanded(p, v, x)
        assert torch.allclose(ref[1], direct, atol=1e-13, rtol=0) and torch.equal(
            ref[-1], direct > 1e-12
        )
    predictions = {k: predict(v, obs, x)[-1] for k, v in arms.items()}
    predictions["direct"] = expanded(p, obs, x) > 1e-12
    predictions["corrupt"] = bad[-1]
    return {
        "seed": seed,
        "truth": truth.tolist(),
        "blocked": blocked,
        "weights": {k: v.tolist() for k, v in arms.items()},
        "l1": {k: float((truth - v).abs().sum()) for k, v in arms.items()},
        "changed": int((bad[-1] != clean[-1]).sum()),
        "arms": {k: counts(clean[-1], v, y) for k, v in predictions.items()},
    }


def study(seeds=SEEDS):
    test = {}
    for i, mode in enumerate(MODES):
        wires = [episode(mode, seed + i * 10000) for seed in seeds]
        arms = reduce([w["arms"] for w in wires])
        err = {k: sum(z["l1"][k] for z in wires) / len(wires) for k in wires[0]["l1"]}
        test[mode] = {
            "wires": wires,
            "arms": arms,
            "l1": err,
            "changed": sum(w["changed"] for w in wires),
            "blocked": {
                k: sum(w["blocked"][k] for w in wires) for k in wires[0]["blocked"]
            },
        }
    checks = {
        k: wins(test[k]["arms"], a)
        for k, a in (
            ("report", "threshold"),
            ("failure", "threshold"),
            ("selection", "pooled"),
        )
    }
    checks["error"] = all(
        t["l1"]["joint"] < t["l1"]["uniform"] for k, t in test.items() if k != "shift"
    )
    return {
        "test": test,
        "checks": checks,
        "passed": all(checks.values()),
        "restored": True,
        "candidate": all(wins(t["arms"], "direct") for t in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
