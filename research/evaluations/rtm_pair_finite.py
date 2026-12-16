"""R871. Finite calibration of provenance from ties or verified mismatches."""

from math import comb

import numpy as np
import rtm_pair_identify as task
import torch

repeated = task.repeated


def rates(kind):
    if kind == "tie":
        return [task.moments(*args)[1] for args in task.WORLDS.values()]
    assert kind == "verified"
    return [e for _, e in task.WORLDS.values()]


def calibration(n, chances):
    table = np.array([[comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)] for p in chances])
    np.testing.assert_allclose(table.sum(1), 1, rtol=0, atol=1e-12)
    return table


def risks(pairs, y, table, *, assumed=None):
    _, off, on, r = np.moveaxis(pairs, 2, 0)
    target = y[:, None, :, None, None, :]
    losses = np.zeros((2, 4, 32))
    assert table.shape[0] == 2
    for bits in task.BITS:
        p = np.stack([repeated.law(bits, *v) for v in task.WORLDS.values()])
        likelihood = (table if assumed is None else assumed).T @ p
        for j in range(0, len(likelihood), 16):
            a, b = likelihood[j : j + 16].T[..., None, None, None, None, None, None]
            weight = r * b / ((1 - r) * a + r * b)
            loss = (off + weight * (on - off) - target) ** 2
            for world, dist in enumerate(p):
                inc = (loss * dist.reshape(1, 1, 2, 1, 1, 1, 1)).mean((2, 4, 5, 6))
                losses[world] += np.einsum("t,tij->ij", table[world, j : j + 16], inc)
    return losses


def assess(pairs, y, novel):
    fixed = risks(pairs, y, np.ones((2, 1)))
    known = risks(pairs, y, np.eye(2))
    results = {}
    for k in ("tie", "verified"):
        rows = []
        for n in (4, 16, 64):
            table = calibration(n, rates(k))
            loss = risks(pairs, y, table)
            gain = (fixed - loss).mean(0)
            bounds = repeated.pair.audit.bootstrap(gain.reshape(4, 4, 8).mean(-1))
            mean = float(gain.mean())
            unseen = float(gain[novel].mean())
            rows.append(
                {
                    "n": n,
                    "worldError": float(0.5 * table.min(0).sum()),
                    "brier": float(loss.mean()),
                    "gain": mean,
                    "byWorld": (fixed - loss).mean((1, 2)).tolist(),
                    "bounds": bounds,
                    "novelGain": unseen,
                    "pass": bool(mean >= 0.0001 and bounds[0] > 0 and unseen >= 0) if n == 64 else None,
                }
            )
        results[k] = rows
    return {
        "fixed": float(fixed.mean()),
        "known": float(known.mean()),
        "calibration": results,
        "verifiedBetter": results["verified"][-1]["gain"] > results["tie"][-1]["gain"],
        "pass": all(rows[-1]["pass"] for rows in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    reports = {k: assess(*args) for k, args in zip(("827", "848"), repeated.panels(), strict=True)}
    repeated.signed.b.decoder.print_report(
        {
            "run": 871,
            "newTargets": 0,
            "heldTargets": 2048,
            "simulated": True,
            "panels": reports,
            "pass": all(r["pass"] for r in reports.values()),
        }
    )
