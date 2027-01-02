"""R5623. Exact risk when the source-switch rate must be inferred from prior checks."""

import json
from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
import rtm_carry_online_budget_confirmation_cross_read as io
import rtm_carry_online_budget_confirmation_source_shift as shift

REG = "dea73cd94af63bcfa2ca4d999adc172dee91f14f"
DEST = shift.DEST.with_name("rtm-autoresearch-5623-confirmation-source-hazard.json")
RAW = DEST.with_suffix(".npz")
SIZES = (0, 8, 64, 256)
RISKS = (Fraction(1, 8), Fraction(1, 5))
KEYS = [(m, t) for m in SIZES for t in range(m + 1)]


def vote(p):
    return sum(comb(16, k) * p**k * (1 - p) ** (16 - k) for k in range(12, 17))


A = vote(Fraction(9, 10))
B = vote(Fraction(1, 2))


def probability(s):
    if not 0 <= s <= 1:
        raise ValueError("Invalid switch rate")
    return float(A * (1 - A) + B * (1 - B) + s * (A - B) ** 2)


def audit(s):
    total = 0
    for old, now, pre, post in product((0, 1), repeat=4):
        v0, v1 = (B, A)[old], (B, A)[now]
        total += (
            (s if old != now else 1 - s)
            * (v0 if pre else 1 - v0)
            * (v1 if post else 1 - v1)
            * (pre != post)
            / 2
        )
    return total


def posterior(m):
    if m not in SIZES:
        raise ValueError("Unexpected number of checks")
    k = np.arange(m + 1)
    probs = np.array([probability(s) for s in RISKS])[:, None]
    loglike = k * np.log(probs) + (m - k) * np.log1p(-probs)
    w = np.exp(loglike) * np.array([float(comb(m, int(t))) for t in k])
    high = np.exp(loglike[1] - np.logaddexp(*loglike))
    estimate = 0.125 + 0.075 * high
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(w[1] / w.sum(0), high, atol=1e-12, rtol=0)
    return w, high, estimate


def evaluate(n, law, s, weights):
    summary, mass, target, required = law
    s = np.asarray(s, float).reshape(-1, 1)
    k = np.arange(n + 1)
    h = 9.0**k / (5.0**n + 9.0**k)
    a = 0.5 + 0.4 * (s + (1 - 2 * s) * h)
    p = shift.combine(a[..., None], shift.E, shift.R, shift.Q)
    excess = ((p - target) ** 2 * mass).sum((-1, -2))
    risk = ((target * (1 - p) ** 2 + (1 - target) * p**2) * mass).sum((-1, -2))
    np.testing.assert_allclose(risk, summary["bayes"] + excess, atol=1e-12, rtol=0)
    down = p[..., shift.DOWN].mean(-1) < 0.5
    up = p[..., shift.UP].mean(-1) > 0.5
    if not np.array_equal(down, up):
        raise ArithmeticError("Inconsistent conditional decision")
    false = (
        (down & ~required) @ mass[:, shift.CONFLICT].sum(1) / summary["conflictMass"]
    )
    missed = (
        (~down & required) @ mass[:, shift.CONFLICT].sum(1) / summary["conflictMass"]
    )
    error = (down != required).any(-1)
    values = np.stack((risk, excess, false, missed, error), axis=-1)
    return weights @ values, values, down


def report():
    for s in RISKS:
        if float(audit(s)) != probability(s):
            raise ArithmeticError("Vote law mismatch")
    ref = [shift.population(n, s) for s, n in shift.CELLS]
    modes = ("blind", "prior", "ignore", "conservative", "known")
    fields = ("brier", "excess", "falseMass", "missedMass", "transitionError")
    results = []
    raw = {"keys": KEYS, "fields": fields, "modes": modes}
    for m in SIZES:
        w, high, estimate = posterior(m)
        np.testing.assert_allclose(w.mean(0) @ estimate, 0.1625, rtol=0, atol=1e-12)
        raw[f"weights_{m}"] = w
        raw[f"posterior_{m}"] = high
        raw[f"estimate_{m}"] = estimate
        by = []
        for j, ((s, n), law) in enumerate(zip(shift.CELLS, ref, strict=True)):
            row = []
            for i, p in enumerate([estimate, 0.1625, 0, 0.25, float(s)]):
                ans, values, flip = evaluate(
                    n, law, p, w[RISKS.index(s)] if i == 0 else np.ones(1)
                )
                row.append(ans)
                if i == 0:
                    raw[f"scores_{m}_{j}"] = values
                    raw[f"flip_{m}_{j}"] = flip
            by.append(row)
        by = np.array(by)
        raw[f"cells_{m}"] = by
        summary = {
            mode: dict(zip(fields, line.tolist(), strict=True))
            for mode, line in zip(modes, by.mean(0), strict=True)
        }
        if max(by[:, -1, 1]) > 1e-12 or (by[:, -1, 4] != 0).any():
            raise ArithmeticError("Failed to reconstruct known hazard")
        if m == 0:
            np.testing.assert_allclose(by[:, 0], by[:, 1], rtol=0, atol=1e-12)
        results.append(
            {
                "blocks": m,
                "cost": 32 * m,
                "riskBrier": float(w.mean(0) @ (high * (1 - high))),
                "policy": summary,
            }
        )
    return {
        "run": 5623,
        "registration": REG,
        "a": float(A),
        "b": float(B),
        "q": [probability(s) for s in RISKS],
        "cells": [law[0] for law in ref],
        "axes": {
            "cells": "law mode field",
            "flip": "disagreement count t by historical success count k",
            "scores": "t by field, blind estimate only",
            "weights": "risk by t",
        },
        "results": results,
        "decreasing": bool(
            (np.diff([c["policy"]["blind"]["brier"] for c in results]) < 0).all()
        ),
    }, raw


def save(doc, raw):
    doc["raw"] = io.write_arrays(RAW, run=5623, registration=REG, **raw)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if data != DEST.read_text():
        raise ValueError("Changed exact reference")
    print(io.sha(DEST))


if __name__ == "__main__":
    save(*report())
