"""BRUSHFINCH. An independent polarity reference on the actual command cohort."""

import json

import rtm_repair_memodaydory_leaftosser as l
import torch

SEEDS = range(32301001, 32301009)
MODES = (*l.MODES, "both", "copy")
P = torch.tensor([[11, 2, 3], [2, 11, 3], [2, 2, 12]], dtype=l.D) / 16


def sample(idx, g, mode, live):
    c = l.C[idx]
    j = l.sign(c / 2, g)
    a = l.sign(c * 0.75, g)
    b = l.sign(c * 0.75, g)
    if mode == "report":
        j = -j
    if live and mode in ("shift", "both"):
        j, a = -j, -a
        if mode == "both":
            b = -b
    if live and mode == "copy":
        b = torch.where(
            (c == 0) & (torch.rand(c.shape, generator=g, dtype=l.D) < 9 / 16), a, b
        )
    return torch.stack((j, a, b), 1)


def estimate(rows, weights, orient, gains):
    def fit(r):
        x = orient * r[:, 1] / gains[0]
        y = r[:, 2] / gains[1]
        active = (x * y).mean()
        mean = (x + y).mean() / 2
        result = torch.stack(
            ((active + mean) / 2, (active - mean) / 2, 1 - active)
        ).clamp_min(0)
        return result / result.sum()

    return sum(w * fit(r) for r, w in zip(rows, weights, strict=True))


def models(mode, g):
    pre = l.sign(torch.full((1024,), 0.5, dtype=l.D), g)
    ctrl = [sample(torch.full((512,), i), g, mode, False) for i in range(3)]
    i, j = {"selection": (0, 1), "obey": (1, 1), "failure": (2, 2), "copy": (2, 2)}.get(
        mode, (0, 0)
    )
    rows = [sample(l.draw(P[a], n, g), g, mode, True) for a, n in [(i, 512), (j, 1536)]]
    w = [0.75, 0.25]
    allrows = torch.cat(rows)
    ref, blocked = l.estimate(ctrl, rows, 2, w)
    orient = 1 if float(allrows[:, 1:].prod(1).sum()) >= 0 else -1
    known = [0.75, 0.75]
    fit = ((ctrl[0][:, 1:] - ctrl[1][:, 1:]).mean(0) / 2).clamp_min(0.25)
    arms = {
        "joint": estimate(rows, w, orient, known),
        "calibrated": estimate(rows, w, orient, fit),
        "raw": estimate(rows, w, 1, known),
        "reference": ref,
        "pooled": estimate([allrows], [1], orient, known),
        "uniform": l.UNIFORM,
        "always": l.MINUS,
        "never": l.PLUS,
        "threshold": l.MINUS if pre.mean() - allrows[:, 0].mean() >= 0.125 else l.PLUS,
    }
    return arms, orient, blocked, 0.75 * P[i] + 0.25 * P[j]


def episode(mode, seed):
    g = torch.Generator().manual_seed(seed)
    arms, orient, blocked, p = models(mode, g)
    idx = l.draw(p, 1024, g)
    obs = l.sign(l.C[idx] / 2, g)
    x = l.sign(torch.zeros((1024, 2, 3), dtype=l.D), g)
    y = x[torch.arange(len(x)), :, idx] > 0
    q = arms["joint"]
    clean = l.predict(q, obs, x)
    bad = l.predict(q, -obs, x)
    for z, ref in ((obs, clean), (-obs, bad), (obs, clean)):
        assert all(
            torch.equal(a, b) for a, b in zip(l.predict(q, z, x), ref, strict=True)
        )
        alt = l.expanded(q, z, x)
        assert torch.allclose(alt, ref[1], rtol=0, atol=1e-13) and torch.equal(
            alt > 1e-12, ref[-1]
        )
    predictions = {k: l.predict(v, obs, x)[-1] for k, v in arms.items()}
    predictions.update(direct=l.expanded(q, obs, x) > 1e-12, corrupt=bad[-1])
    return {
        "seed": seed,
        "orientation": orient,
        "blocked": blocked,
        "truth": p.tolist(),
        "weights": {k: v.tolist() for k, v in arms.items()},
        "changed": int((clean[-1] != bad[-1]).sum()),
        "l1": {k: float((v - p).abs().sum()) for k, v in arms.items()},
        "arms": {k: l.counts(clean[-1], v, y) for k, v in predictions.items()},
    }


def study(seeds=SEEDS):
    test = {}
    for i, mode in enumerate(MODES):
        wires = [episode(mode, seed + i * 10000) for seed in seeds]
        arms = l.reduce([w["arms"] for w in wires])
        err = {k: sum(z["l1"][k] for z in wires) / len(wires) for k in wires[0]["l1"]}
        test[mode] = {
            "wires": wires,
            "arms": arms,
            "l1": err,
            "flips": sum(w["orientation"] < 0 for w in wires),
            "changed": sum(w["changed"] for w in wires),
        }
    checks = {
        a: l.wins(test[k]["arms"], a)
        for k, a in (
            ("shift", "reference"),
            ("shift", "uniform"),
            ("selection", "pooled"),
        )
    }
    checks["error"] = all(test[k]["l1"]["joint"] < 0.15 for k in l.MODES)
    return {
        "test": test,
        "checks": checks,
        "passed": all(checks.values()),
        "restored": True,
        "candidate": all(l.wins(t["arms"], "direct") for t in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
