"""R7389. Dual optimality, held-out expectations and omissions by independent paths."""

import numpy as np
import rtm_repair_forwardrisk_score as s
from rtm_repair_forwardrisk_counts import certificate, independent
from rtm_repair_reproduce import compare

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7389, "verify")


def gates(g, passed):
    diff = np.stack([g[..., 4] - g[..., i] for i in (1, 2, 8, 0)], -1)
    avg = diff.mean((1, 2))
    worst = diff.mean(2).min(1)
    robust = (
        np.stack([np.delete(diff, i, axis=2).mean((1, 2)) for i in range(8)]).min(0)
        > 1e-12
    )
    ok = (
        passed[:, None] & robust & (avg >= np.array([0.01, -0.005, 0.01, 0.03]) - 1e-12)
    )
    improvement = worst[:, 0] - (diff[..., 0] - diff[..., 1]).mean(2).min(1)
    return {
        "avg": avg,
        "worst": worst,
        "reduction": improvement,
        "priority": ok[:, 0] & (worst[:, 0] >= -0.01 - 1e-12),
        "internal": ok[:, 2:],
        "safer": passed
        & (avg[:, 1] >= -0.005 - 1e-12)
        & (improvement >= 0.005 - 1e-12),
    }


def proof(z):
    env = z["env"]
    values = []
    for j, n in enumerate((12, 36), 1):
        x = z["policy"][:, j]
        y = z[f"dual{n}"]
        gap = certificate(env[:n], x, y)
        rows = np.r_[np.arange(n), np.arange(36, 172)]
        a, b, c = z["matrix"][rows], z["rhs"][rows], z["objective"]
        if (
            (a @ x > b + 1e-9).any()
            or (y @ a < c - 1e-9).any()
            or abs(y @ b - c @ x) > 1e-9
        ):
            raise ValueError("Saved program is inconsistent with certificate")
        values.append([x @ c, gap, np.max(a @ x - b)])
    return np.array(values)


def report():
    idx, truth, _, z = s.inputs()
    evidence = proof(z)
    f = io.load(p.prior.old.base.DEST, PINS[7372])
    got = io.load(s.DEST, PINS[7388])
    env = np.vstack([z["env"], s.panels()])
    g = independent(idx, truth, f["raw"], env, z["policy"])
    y = gates(g[:, 36:81], f["passed"])
    compare(got, {"groups": g, "env": env, **y})
    return {
        "run": 7389,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7372, 7387, 7388)],
        "layout": "Certificate objective, absolute gap, largest signed constraint residual for both LPs. Recomputed all 87 environment branches.",
    }, {
        "certificate": evidence,
        "priority": y["priority"],
        "internal": y["internal"],
        "safer": y["safer"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
