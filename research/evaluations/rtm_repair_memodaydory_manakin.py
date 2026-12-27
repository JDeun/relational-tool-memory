"""MANAKIN. Resolve confusable directions with an erasure contrast."""

import json

import rtm_repair_memodaydory_ovenbird as g
import torch
from rtm_repair_memodaydory_ovenbird import A, D, h, m, q, s

SEEDS = range(29501001, 29501009)
TIED = g.BASE._replace(c=(15 / 49, 10 / 49, 24 / 49))
ENV = {
    "usual": (g.BASE, 0.0),
    "aligned": (g.BASE, 24 / 25),
    "rare": (g.RARE, 0.0),
    "tie": (TIED, 1.0),
}


def signals(x, checks, rho):
    eye = torch.eye(x.shape[-1], dtype=D)
    obs = x.transpose(1, 2) @ x / 2 - eye
    scores = 1 - checks[0] * checks[1] / rho**2
    return obs.mean(0) / A**2, (scores[:, None, None] * obs).mean(0) / A**2


def matrices(mats, law, S, H):
    weighted = mats * m.probs(law)[:2, None, None]
    base = (weighted @ weighted).sum(0)
    delta = S - torch.eye(len(S), dtype=D)
    corrected = base - 2 * (delta @ delta)
    return {
        "weighted": base,
        "covariance": corrected,
        "erase": H,
        "spectral": corrected + H,
        "previous": (mats @ mats).sum(0),
    }


def fits(d, ask, labels):
    checks = {}

    def audit(a, t):
        out = ask(a, t)
        if int(a[0]) == 4:
            checks[int(t[0])] = out
        return out

    report, law = g.estimate(d, audit)
    mats = g.moments(d.x, d.o, report, law)
    S, H = signals(d.x, checks, law.rho)
    scores = matrices(mats, law, S, H)
    models = {}
    for key, matrix in scores.items():
        axis = torch.linalg.eigh(matrix)[1][:, -1]
        signed = axis if axis @ labels[:16].mean(0) >= 0 else -axis
        models[key] = g.lift(signed, mats)
    models["plain_first"] = g.lift(labels[:16].mean(0), mats)
    models["full_anchor"] = g.lift(labels.mean(0), mats)
    return models, law


def episode(seed, law, overlap):
    generator = torch.Generator().manual_seed(seed)
    axes = torch.linalg.qr(torch.randn(8, 3, dtype=D, generator=generator))[
        0
    ].T.contiguous()
    axes[2] = overlap * axes[1] + (1 - overlap**2) ** 0.5 * axes[2]
    d, ask, _ = h.trial(seed + 1000, 4096, axes, law)
    plain = q.plain(seed + 2000, 8192, axes[0])
    labels = (s.combine(plain.x, plain.mean) * (2 * plain.y - 1)[..., None]).reshape(
        -1, 8
    )
    models, p = fits(d, ask, labels)
    base = q.plain(seed + 3000, 1024, axes[0])
    fresh, _, t = h.trial(seed + 4000, 1024, axes, law)
    out = g.evaluate(models, base, fresh, p, t)
    return {**out, "alignment": {k: float(v[0] @ axes[0]) for k, v in models.items()}}


def wiring(seed):
    return {
        "seed": seed,
        "rows": {
            k: episode(seed + 10000 * j, *v) for j, (k, v) in enumerate(ENV.items())
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in ENV:
        rows = [w["rows"][k] for w in wires]
        test[k] = {
            j: s.summary([r[j] for r in rows], "spectral") for j in ("general", "tool")
        }
        test[k]["alignment"] = {
            mode: sum(v["alignment"][mode] for v in rows) / len(rows)
            for mode in rows[0]["alignment"]
        }
    wins = {
        j: all(
            s.robust(test[k][j], v)
            for k in ("aligned", "tie")
            for v in ("previous", "plain_first")
        )
        for j in ("general", "tool")
    }
    kept = all(
        test[k][j]["arms"]["previous"]["single"]["delta"] >= -0.005 * test[k][j]["n"]
        for k in ("usual", "rare")
        for j in ("general", "tool")
    )
    direct = all(s.robust(test[k]["tool"], "direct_spectral") for k in ENV)
    return {
        "wires": wires,
        "test": test,
        "wins": wins,
        "kept": kept,
        "passed": kept and all(wins.values()),
        "candidate": direct and kept and all(wins.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
