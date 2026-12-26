"""R7346. Evaluate rule narrowing separately from historical direction recovery."""

import numpy as np
import rtm_repair_rulefactor_policy as p

io, PINS = p.io, p.PINS
LOCK = "2dfde17d2e701d0e41524d30f00c59d9f5e729e164417378520007c92765c670"
COMMIT = "9ae7502243413fdb3086de85ddc10122ff43b024"
DEST = p.file(7346, "score")
EPS = 1e-12


def passes(d):
    avg = d.mean((0, 1))
    return (
        (avg.mean() >= 0.01 - EPS)
        and ((avg.sum() - avg).min() > EPS * (len(avg) - 1))
        and (d.mean(2).min() >= -0.01 - EPS)
    )


def integrate(idx, choice, score):
    p = np.array([0.25, 0.5, 0.70, 0.95])
    prior = np.repeat(((1 - p) / 3)[:, None], 4, 1)
    prior[:, 0] = p
    probe = np.array([[0.95, 0.05], [0.8, 0.2], [0.65, 0.35]])
    vote = np.where(abs(score) > EPS, np.sign(score), 0.0)
    value = 0.5 + np.einsum(
        "ah,eb,jhbtm,t->aetjm", prior, probe, vote, 0.5 - idx[:, 2], optimize=True
    )
    pick = choice[idx[:, :2] @ np.array([2, 1])]
    ticket = np.stack((value[:, :, np.arange(128), pick], value.mean(-2)), -2)
    groups = np.stack([ticket[:, :, idx[:, 0] == g].mean(2) for g in range(8)], 2)
    full = groups[..., 0, 3]
    gaps = np.stack(
        (full - groups[..., 0, 2], full - groups[..., 1, 3], groups[..., 0, 4] - full),
        -1,
    )
    passed = np.array(
        [
            passes(gaps[:, :, :6, 0]),
            passes(gaps[:, :, :6, 1]),
            passes(gaps[:, :, 6:, 2]),
        ]
    )
    return {"groups": groups, "gaps": gaps, "passed": passed}


def inputs():
    if LOCK != PINS[7345]:
        raise ValueError("Changed program evidence")
    return p.inputs(), io.load(p.DEST, LOCK)


def report():
    d, f = inputs()
    return {
        "run": 7346,
        "registration": p.REG,
        "sources": [PINS[7339], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by history quality, probe swap rate, task, active/uniform and method. Gaps for full vs orientation, active vs uniform, fallback vs full.",
    }, integrate(d["index"], f["active"], f["score"])


if __name__ == "__main__":
    io.save(DEST, *report())
