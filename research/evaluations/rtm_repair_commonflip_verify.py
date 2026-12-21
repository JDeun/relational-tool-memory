"""R7008. Exact shared reversal counts, fresh stopping and reader thresholds."""

from fractions import Fraction
from math import sqrt

import numpy as np
import rtm_repair_commonflip_policy as src
import rtm_repair_transferpanel_verify as panel

glass = panel.glass
io, PINS = src.io, src.PINS
DEST = src.file(7008, "verify")
C = sorted([Fraction(i, 20) for i in range(11)] + [Fraction(11, 72), Fraction(13, 36)])
METHODS = [1, 15, 4, 5, 6, 10, 11]
PAIR_COST = Fraction(4, 200)


def histories():
    """Reverse all six reported signs, keeping the underlying path fixed."""
    base = glass.live.worlds()[0]
    index = np.ravel_multi_index((1 - glass.live.OBS).T, (3,) * 6)
    flipped = base[:, index]
    if not np.array_equal(flipped, base[::-1]):
        raise ValueError("Broken path symmetry")
    fresh = []
    for c in C:
        # Even 2 * DEN * 72 is below 2**50. Products of counts below use Python ints.
        a, b = c.numerator, c.denominator
        counts = (b - a) * base + a * flipped
        if not np.array_equal(counts.sum(0), b * base.sum(0)):
            raise ValueError("Controls reveal the common reversal")
        # Integrate out all histories and put the newest check first.
        fresh.append(counts.reshape(2, 81, 3, 3).sum(1).transpose(0, 2, 1))
    return fresh


def loss(counts):
    """Return total Brier loss, before dividing by the population size."""
    p, q = counts.reshape(2, -1).sum(1).tolist()
    return Fraction(p * q, p + q)


def optimum(counts):
    """Try all stopping times up to two fresh checks, with ties going to stop."""
    stop = loss(counts)
    if counts.ndim == 1:
        return stop, 0
    size = int(counts.sum())
    cost, calls = PAIR_COST * size, 4 * size
    for child in counts.transpose(1, 0, *range(2, counts.ndim)):
        value, used = optimum(child)
        cost += value
        calls += used
    return (cost, calls) if cost < stop else (stop, 0)


def gain(counts):
    """Expected reduction in Brier loss from querying one more pair."""
    return (loss(counts) - sum(loss(counts[:, k]) for k in range(3))) / int(
        counts.sum()
    )


def reference():
    fresh = histories()
    beliefs = np.zeros((len(C), 3, 3), object)
    outcomes, risk, calls = [], [], []
    for i, table in enumerate(fresh):
        size = int(table.sum())
        value, used = optimum(table)
        risk.append(value / size)
        calls.append(Fraction(used, size))
        # Accuracy always uses the first responding check, independent of optimal cost.
        first = table.sum(-1)
        first[:, 1] = 0
        first += table[:, 1, :]
        for y, (p, q) in enumerate(first.T.tolist()):
            beliefs[i, 0, y] = Fraction(p - q, p + q)
        beliefs[i, 1] = beliefs[0, 0]
        outcomes.append(first / size)
    grid = np.unique(beliefs)
    joint = np.zeros((len(C), 3, 2, len(grid)))
    for i, rule, y in np.ndindex(beliefs.shape):
        j = np.searchsorted(grid, beliefs[i, rule, y])
        joint[i, rule, :, j] += outcomes[i][:, y]
    # A sign reversal scales the centered posterior by (1-2c), so the
    # one-check value at the root scales by its square. Silence resets the prior.
    root = fresh[0]
    cutoff = (1 - sqrt(PAIR_COST / gain(root))) / 2
    if any(optimum(root[:, k])[1] for k in (0, 2)):
        raise ValueError("Further observation profitable after a response")
    return (
        {
            "c": np.array(C, float),
            "h": beliefs.astype(float),
            "grid": grid.astype(float).round(14),
            "oracle": oracle(grid),
        },
        joint,
        {
            "risk": np.array(risk, float),
            "calls": np.array(calls, float),
            "cutoff": np.asarray(cutoff),
            "afterResponse": np.array([gain(x[:, 2]) for x in fresh], float),
            "marginalError": np.zeros(len(C)),
            "joint": joint,
        },
    )


def oracle(grid):
    """A strong target follows u. The weak target switches at P(copy)=3/8."""
    u, z, d, role = 2 * np.indices((2, 2, 2, 2)) - 1
    result = []
    for h in grid:
        neg = int(h < -Fraction(1, 4)) - int(h > -Fraction(1, 4))
        pos = int(h > Fraction(5, 8)) - int(h < Fraction(5, 8))
        weak = u * np.where(z < 0, neg, pos)
        result.append(np.where(d * role == u, u, weak))
    return np.array(result, np.int8)


def verify(data, count, captures, policy, score):
    want, joint, metrics = reference()
    if not np.array_equal(want.pop("oracle"), policy["oracle"]):
        raise ValueError("Incorrect hard-role threshold or tie")
    grid = want["grid"]
    weights = glass.paired.read(data, "weights", (2, 2, 2))
    choice = np.stack(
        [
            panel.decode({**raw, "transfer": w}, grid, data["route"])[0][METHODS]
            for raw, w in zip(captures, weights, strict=True)
        ]
    )
    if not np.array_equal(choice, policy["choice"]):
        raise ValueError("Incorrect policy choices")
    side = glass.requested(data, panel.EN, panel.KO, panel.tools)
    signs = glass.path_signs(data, panel.tools)
    latent = glass.archive.latent(count, signs, glass.archive.activation(count))
    metrics["rate"] = glass.live.expected(choice, latent, side, joint)
    errors = {}
    for raw, targets in ((policy, want), (score, metrics)):
        for key, target in targets.items():
            delta = abs(glass.paired.read(raw, key, target.shape) - target)
            errors[key + "Error"] = delta.max(-1) if key == "rate" else delta
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect posterior, acquisition cost or setting accuracy")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(metrics["rate"].size),
        "decisions": np.asarray(choice.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(panel.src.DEST, PINS[7000])
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    captures = [
        io.load(panel.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 7001)
    ]
    policy = io.load(src.DEST, PINS[7006])
    score = io.load(src.file(7007, "score"), PINS[7007])
    return {
        "run": 7008,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 7000, 7001, 7002, 7006, 7007)],
        "layout": "Enumerate all 729 control histories and optimize fresh stopping by exact conditional loss. Check hard-role ties and all ticket rates under the fixed first-response rule. Calls and risk use optimal stopping separately.",
    }, verify(data, count, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
