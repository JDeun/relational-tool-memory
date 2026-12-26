"""R6411. Recompute source transitions and resolved-case counts independently."""

from itertools import product

import numpy as np
import rtm_repair_focus_direct as direct
from rtm_repair_cause_check import reweight

history = direct.history
drift = direct.drift
score = direct.score
io = score.io
PINS = score.PINS
DEST = score.data.file(6411, "audit")


def hit(r):
    correct = 0.0
    for initial in (0.2, 0.8):
        for seq in product((0, 1), repeat=4):
            k = sum(seq)
            predicted = 1 if k > 2 else 0 if k < 2 else 0.5
            for changed, probability in ((False, 1 - r), (True, r)):
                next_p = (1 - initial) if changed else initial
                paid = predicted * next_p + (1 - predicted) * (1 - next_p)
                correct += (
                    0.5 * initial**k * (1 - initial) ** (4 - k) * probability * paid
                )
    return correct


def resolved(q, n):
    states = np.ones(1)
    for _ in range(n):
        states = np.convolve(states, [1 - q, q])
    return states


def report():
    c, z, _, _, _, _, _ = score.inputs()
    f = io.load(drift.DEST, PINS[6407])
    h = io.load(history.DEST, PINS[6408])
    a = io.load(direct.adapt.DEST, PINS[6409])
    d = io.load(direct.DEST, PINS[6410])
    errors = []

    def inspect(left, right):
        error = np.max(np.abs(left - right))
        if not np.isfinite(error) or error > 1e-12:
            raise ArithmeticError("Drift verification failed", error)
        errors.append(error)

    base = reweight(c, z, 0.1, 0.2)
    context = z["context"].copy()
    context[:, 3] ^= 1
    alt = reweight(c, {**z, "context": context}, 0.1, 0.2)
    inspect(base, z["weight"] / z["weight"].sum())
    inspect(alt, base[f["lookup"][2]])
    inspect(f["rate"][:, :, :, ::-1, ::-1], f["rate"])
    inspect(f["rate"][:, :, :, :, 1], f["rate"][:, :, :, 0:1, 1])
    inspect(a["rate"][:, :, :, :, ::-1], a["rate"])
    inspect(d["direction"][:, ::-1], d["direction"])
    probabilities = np.array([hit(r) for r in drift.GRID])
    inspect(probabilities, h["hit"])
    for j, n in enumerate(history.COUNTS):
        mass = np.stack([resolved(q, n) for q in probabilities])
        inspect(mass, h[f"mass{n}"])
        posterior = mass.T / mass.sum(0)[:, None]
        inspect(posterior, h[f"posterior{n}"])
        # Use the target label as truth and sum each allowed response directly.
        reward = []
        for i in range(n + 1):
            mask = d[f"mask{n}"][i]
            weights = mask / mask.sum(1, keepdims=True)
            y = d[f"sign{n}"][i]
            terms = []
            for w in (base, alt):
                credit = np.zeros_like(weights)
                for bit in (0, 1):
                    possible = (c["answers"] == bit).T
                    signed = (w * (1 - 2 * z["target"])) @ possible
                    credit += ((w @ possible) + y[:, :, bit] * signed) / 2
                terms.append(credit)
            expect = posterior[i] @ drift.GRID
            value = terms[0] * (1 - expect) + terms[1] * expect
            inspect((value * weights).sum(1), value.max(1))
            ends = np.array([(x * weights).sum() for x in terms])
            inspect(ends, d[f"ends{n}"][i])
            reward.append(ends[0] * (1 - drift.GRID) + ends[1] * drift.GRID)
        inspect((mass * np.stack(reward).T).sum(1), d["direction"][j])
    return {
        "run": 6411,
        "registration": drift.REG,
        "sources": [PINS[n] for n in (6376, 6378, 6407, 6408, 6409, 6410)],
        "layout": "Absolute errors for original and flipped observation masses, reversal symmetry, audit outcomes, binomial recurrence, posterior and observed direction scores.",
    }, {"error": np.asarray(errors)}


if __name__ == "__main__":
    io.save(DEST, *report())
