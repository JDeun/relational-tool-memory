"""R846. Integrate over the full finite calibration sample without observing current reliability."""

from math import comb

import numpy as np
import rtm_pair_signal as signal

pair = signal.pair
STABLE = ((0.1, 0.1), (0.2, 0.2))
SHIFTS = ((0.05, 0.35), (0.35, 0.05), (0.05, 0.5), (0.5, 0.05))


def binomial(n, p):
    mass = np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-14, rtol=0)
    return mass


def estimate(k, n):
    return min(0.5, (k + 1) / (n + 2))


def losses(pairs, y):
    prior, off, on, r = np.moveaxis(pairs, 2, 0)
    flag = np.arange(2, dtype=bool).reshape(1, 2, 1, 1, 1, 1)
    target = y[:, None, :, None, None, :]

    def squared(pred):
        return ((pred - target) ** 2).mean((1, 3, 4, 5))

    def arms(assumed):
        return np.stack([squared(off + signal.weight(r, z, assumed) * (on - off)) for z in (flag, ~flag)])

    reference = squared(prior)
    np.testing.assert_allclose(arms(0.5), np.stack([reference, reference]), atol=1e-12, rtol=0)
    return arms


def compare(candidate, base, novel):
    delta = base - candidate
    return {
        "gain": float(delta.mean()),
        "bounds": pair.audit.bootstrap(delta.reshape(4, 4, -1).mean(-1)),
        "novel": float(delta[novel].mean()),
    }


def risk(arms, error):
    return (1 - error) * arms[0] + error * arms[1]


def score(pairs, y, novel):
    arms = losses(pairs, y)
    rows = []
    for n in (4, 16, 64):
        lookup = np.stack([arms(estimate(k, n)) for k in range(n + 1)])
        for past, current in STABLE + SHIFTS:
            averaged = np.tensordot(binomial(n, past), lookup, axes=1)
            candidate = risk(averaged, current)
            comparisons = {
                name: compare(candidate, risk(arms(rate), current), novel)
                for name, rate in (("ignore", 0.5), ("hard", 0), ("known", current))
            }
            stable = past == current
            primary = (stable and n == 16) or (not stable and n == 64)
            success = comparisons["ignore"]["gain"] >= 0
            if stable:
                success &= comparisons["ignore"]["novel"] >= 0 and all(
                    comparisons[k]["gain"] >= 0.0005 and comparisons[k]["bounds"][0] > 0 for k in ("ignore", "hard")
                )
            rows.append(
                {
                    "n": n,
                    "past": past,
                    "current": current,
                    "brier": float(candidate.mean()),
                    "vs": comparisons,
                    "pass": bool(success) if primary else None,
                }
            )
    return {
        "run": 846,
        "newTargets": 0,
        "heldTargets": y.size,
        "simulatedNoise": True,
        "rows": rows,
        "stablePass": all(r["pass"] for r in rows if r["n"] == 16 and r["past"] == r["current"]),
        "driftPass": all(r["pass"] for r in rows if r["n"] == 64 and r["past"] != r["current"]),
    }


if __name__ == "__main__":
    pair.b.decoder.print_report(score(*pair.load()))
