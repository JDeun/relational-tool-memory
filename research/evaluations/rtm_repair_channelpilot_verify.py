"""R7029. Reconstruct reference ambiguity, pilot inference and adaptive checks."""

from fractions import Fraction
from math import comb

import numpy as np
import rtm_repair_channelpilot_policy as src
import rtm_repair_directionref_verify as old

audit, prior, glass = old.audit, old.prior, old.glass
io, PINS = src.io, src.PINS
DEST = src.file(7029, "verify")
OBS = old.OBS
DEN = 2 * 10 * 35**2 * 100
COST = Fraction(4, 200)


def worlds():
    """Integer path counts with the reference-sharing draw marginalized out."""
    y, r, a = OBS.T
    total = np.zeros((2, 2, len(OBS)), dtype=np.int64)
    for world, (flips, shared) in enumerate(((1, 5), (5, 1))):
        for path, d in enumerate((1, -1)):
            for f, freq in ((1, 10 - flips), (-1, flips)):
                live = np.array([1, 15, 19])
                # In 100 marker trials, five independent errors and 95 correct
                # labels. Sharing a negative flip swaps the corresponding counts.
                pos = 95 if f == 1 else 95 - 18 * shared
                marker = np.where(a == 1, pos, 100 - pos)
                total[world, path] += (
                    freq * live[1 + d * f * y] * live[1 + d * f * r] * marker
                )
    if not (total.sum(-1) == DEN // 2).all() or not np.array_equal(*total.sum(1)):
        raise ValueError("Ordinary observations distinguish environments")
    return total


def pilots():
    """Condition on eight independent, forced-active probes with a known path."""
    mismatch = [
        Fraction(1, 20) + Fraction(9, 10) * c for c in (Fraction(1, 10), Fraction(1, 2))
    ]
    prob = np.array(
        [[comb(8, k) * p**k * (1 - p) ** (8 - k) for k in range(9)] for p in mismatch],
        object,
    )
    posterior = [Fraction(0), Fraction(1, 2), Fraction(1), *(prob[0] / prob.sum(0))]
    return posterior, prob


def solve(total, pi):
    """Minimize unnormalized conditional loss, with stop winning ties."""
    # Eight-probe likelihood denominators make the weighted counts exceed int64.
    a, b = pi.numerator, pi.denominator
    mass = total.astype(object)
    combined = a * mass[0] + (b - a) * mass[1]
    action = {}
    mean = {}

    def visit(state):
        rows = np.all((OBS == state) | (np.array(state) == 2), axis=1)
        p, q = combined[:, rows].sum(1)
        size = p + q
        mean[state] = Fraction(p - q, size)
        best = Fraction(p * q, size)
        pick = -1
        if state.count(2) > 1:
            for j in range(3):
                if state[j] != 2:
                    continue
                loss = COST * size
                for x in (-1, 1) if j == 2 else (-1, 0, 1):
                    loss += visit(state[:j] + (x,) + state[j + 1 :])
                if loss < best:
                    best, pick = loss, j
        action[state] = pick
        return best

    root = (2, 2, 2)
    optimum = visit(root) / (DEN * b)
    sequence = np.full((18, 2), -1, dtype=np.int8)
    h = np.empty(18, object)
    for i, obs in enumerate(OBS.tolist()):
        state = root
        for n in range(2):
            j = action[state]
            if j < 0:
                break
            sequence[i, n] = j
            state = state[:j] + (obs[j],) + state[j + 1 :]
        h[i] = mean[state]
    return sequence, h, optimum


def reference():
    total = worlds()
    posterior, probabilities = pilots()
    sequence, h, optimum = [
        np.stack(x) for x in zip(*(solve(total, pi) for pi in posterior), strict=True)
    ]
    grid = np.unique(h)
    index = np.searchsorted(grid, h)
    grouped = np.zeros((2, len(posterior), 2, len(grid)), dtype=np.int64)
    for j, k in np.ndindex(h.shape):
        grouped[:, j, :, index[j, k]] += total[:, :, k]
    calls = total.sum(1) @ (4 * (sequence >= 0).sum(-1)).T
    brier = np.zeros(calls.shape, object)
    hits = np.zeros_like(brier)
    for p, d in enumerate((1, -1)):
        for k, value in enumerate(grid):
            count = grouped[:, :, p, k].astype(object)
            brier += count * ((d - value) / 2) ** 2
            hits += count * (Fraction(1, 2) if not value else int(d * value > 0))
    risk = (brier + calls.astype(object) * Fraction(1, 200)) / DEN
    for j, pi in enumerate(posterior):
        if risk[0, j] * pi + risk[1, j] * (1 - pi) != optimum[j]:
            raise ValueError("Terminal replay differs from optimal stopping")
    if (sequence[0] != -1).any() or (h[0] != 0).any():
        raise ValueError("Neutral benchmark differs from known B optimum")
    return (
        {
            "obs": OBS,
            "mass": total / DEN,
            "pilot": probabilities.astype(float),
            "marker": np.stack([probabilities[0]] * 2).astype(float),
            "value": optimum.astype(float),
            "sequence": sequence,
            "posterior": np.asarray(posterior, float),
            "h": h.astype(float),
            "grid": grid.astype(float).round(14),
        },
        {
            "calls": calls / DEN,
            "brier": (brier / DEN).astype(float),
            "risk": risk.astype(float),
            "pathRate": (hits / DEN).astype(float),
            "joint": grouped / DEN,
        },
        probabilities,
    )


def mixture(metrics, prob):
    """Keep live outcomes fixed when switching the source of calibration probes."""
    use = np.zeros((2, 6, 12))
    use[:, :2, 1] = 1
    use[:, 2, 3:] = prob
    use[:, 3, 3:] = prob[::-1]
    use[0, 4, 2] = use[1, 4, 0] = 1
    use[:, 5, 0] = 1
    risk = np.einsum("wrj,wj->wr", use, metrics["risk"])
    risk[:, 1:4] += float(8 * COST / 128)
    return {
        "mixRisk": risk,
        "mixRate": np.einsum("wrj,wjmbt->wrmbt", use, metrics["rate"]),
    }


def check_trace(trace):
    _, outputs = prior.tools.library()
    i = np.arange(8)
    j = (i + 1) % 8
    want = np.column_stack(
        [
            outputs[i, 2, 1],
            outputs[j, 2, 1],
            outputs[i, 2, i % 2],
            outputs[j, 2, 1 - i % 2],
        ]
    )
    if not np.array_equal(trace, want):
        raise ValueError("Missing or incorrect forced direction")


def verify(data, count, captures, policy, score):
    check_trace(policy["trace"])
    want, metrics, prob = reference()
    coef = audit.read(data, "coef", (2, 7, 4))
    weights = audit.read(data, "weights", (2, 2, 2))
    rows = []
    for raw, w, fitted in zip(captures, weights, coef, strict=True):
        current = {**raw, "transfer": w}
        decoded = audit.decode(current, data["route"], want["grid"], fitted)
        rows.append((*decoded, *audit.physical(current, data["route"], fitted)))
    choice, role, actual, picked, checks = [
        np.stack(x) for x in zip(*rows, strict=True)
    ]
    restored = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    want.update(
        coef=coef,
        choice=choice,
        role=role,
        checks=checks,
        physicalChoice=actual,
        physicalRole=picked,
        passed=restored,
    )
    side = glass.requested(data, prior.EN, prior.KO, prior.tools)
    signs = glass.path_signs(data, prior.tools)
    latent = glass.archive.latent(count, signs, glass.archive.activation(count))
    metrics["rate"] = glass.live.expected(choice, latent, side, metrics["joint"])
    metrics.update(mixture(metrics, prob))
    errors = {}
    for raw, expected in ((policy, want), (score, metrics)):
        for key, value in expected.items():
            if value.dtype.kind in "biu" or key == "coef":
                if not np.array_equal(raw[key], value):
                    raise ValueError(f"Changed {key}")
                continue
            delta = abs(audit.read(raw, key, value.shape) - value)
            if key == "role":
                delta = delta.reshape(2, 21, -1).max(-1)
            if key in ("joint", "rate", "mixRate"):
                delta = delta.max(-1)
            errors[key + "Error"] = delta
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect pilot policy or expected outcomes")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "decisions": np.asarray(choice.size),
        "checked": np.asarray(metrics["rate"].size),
        "restored": restored,
        "passed": np.asarray(True),
    }


def report():
    data = io.load(prior.src.DEST, PINS[7012])
    trained = io.load(audit.src.DEST, PINS[7009])
    dev = io.load(audit.panel.src.DEST, PINS[7000])
    if not np.array_equal(data["coef"], trained["coef"]) or not np.array_equal(
        data["weights"], dev["weights"]
    ):
        raise ValueError("Changed transfer calibration")
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    captures = [
        io.load(prior.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 7013)
    ]
    policy = io.load(src.DEST, PINS[7027])
    score = io.load(src.file(7028, "score"), PINS[7028])
    return {
        "run": 7029,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 7000, 7009, 7012, 7013, 7014, 7027, 7028)],
        "layout": "Independent observation counts and exact stopping losses. Check eight forced-label traces and posterior likelihoods, live and shifted pilot mixtures, cost, replay and per-ticket outcomes.",
    }, verify(data, count, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
