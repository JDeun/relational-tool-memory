"""R7026. Enumerate reference failures and independently recover the six readers."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_directionref_policy as src
import rtm_repair_rolepanel_verify as prior

audit, glass = prior.audit, prior.glass
io, PINS = src.io, src.PINS
DEST = src.file(7026, "verify")
OBS = np.asarray(list(product((-1, 0, 1), (-1, 0, 1), (-1, 1))))
FLIPS = (0, 3, 5)
SHARED = range(5)
DEN = 2 * 10 * 4 * 35 * 35 * 20


def counts():
    """Draw both errors, the common flip, marker sharing and its independent error."""
    index = {tuple(row): j for j, row in enumerate(OBS)}
    signal = ((1, 19), (0, 15), (-1, 1))
    total = np.zeros((3, 5, 2, 18), dtype=np.int64)
    for i, flips in enumerate(FLIPS):
        for j in SHARED:
            for path, d in enumerate((1, -1)):
                for (f, nf), (share, ns) in product(
                    ((1, 10 - flips), (-1, flips)), ((False, 4 - j), (True, j))
                ):
                    for (y, ny), (r, nr), (a, na) in product(
                        signal, signal, ((1, 19), (-1, 1))
                    ):
                        outcome = (d * f * y, d * f * r, (f if share else 1) * a)
                        total[i, j, path, index[outcome]] += nf * ns * ny * nr * na
    if not (total.sum(-1) == DEN // 2).all():
        raise ValueError("Lost reference path probability")
    return total


def posterior(table, mask):
    p, q = table[:, mask].sum(1).tolist()
    return Fraction(p - q, p + q)


def predictions(total):
    """Condition only on available observations under the reader's stated prior."""
    h = np.zeros((3, 6, 18), object)
    for k, (y, r, a) in enumerate(OBS):
        first = OBS[:, 0] == y
        both = first & (OBS[:, 1] == r)
        seen = first if y else both
        # A fully shared reference under a balanced flip prior gives the fixed
        # reference reader. Its forecast remains fixed in the other environments.
        marker = first & (OBS[:, 2] == a)
        h[:, 0, k] = posterior(total[2, 4], marker)
        h[:, 1, k] = posterior(total[0, 0], seen)
        h[:, 5, k] = posterior(total[0, 0], both)
        for i in range(3):
            h[i, 2, k] = posterior(total[i, 0], seen)
            h[i, 3, k] = posterior(total[i, 0], both)
    return h


def reference():
    total = counts()
    h = predictions(total)
    grid = np.unique(h)
    index = np.searchsorted(grid, h)
    grouped = np.zeros((3, 5, 6, 2, len(grid)), dtype=np.int64)
    for i, rule, obs in np.ndindex(h.shape):
        grouped[i, :, rule, :, index[i, rule, obs]] += total[i, :, :, obs]
    if not (grouped.sum((-1, -2)) == DEN).all():
        raise ValueError("Lost reader probabilities")
    brier = np.zeros(grouped.shape[:3], object)
    hits = np.zeros_like(brier)
    for p, sign in enumerate((1, -1)):
        for k, value in enumerate(grid):
            mass = grouped[..., p, k].astype(object)
            brier += mass * ((Fraction(sign) - value) / 2) ** 2
            reward = Fraction(1, 2) if not value else int(sign * value > 0)
            hits += mass * reward
    calls = np.array([8, 8, 8, 8, 0, 8])
    risk = brier + calls.astype(object) * Fraction(DEN, 200)
    return {
        "c": np.asarray(FLIPS) / 10,
        "calls": calls,
        "rho": np.asarray(SHARED) / 4,
        "h": h.astype(float),
        "grid": grid.astype(float).round(14),
    }, {
        "joint": grouped / DEN,
        "brier": (brier / DEN).astype(float),
        "pathRate": (hits / DEN).astype(float),
        "risk": (risk / DEN).astype(float),
    }


def check_trace(trace):
    """Reconstruct both orderings from actual disabled and enabled stage-1 calls."""
    _, outputs = prior.tools.library()
    settings = np.array([[0, 0, 1, 0], [0, 1, 0, 0]])
    if not np.array_equal(trace, outputs[:, 1, settings]):
        raise ValueError("Incorrect known reference or missing restoration")


def verify(data, count, captures, policy, score):
    check_trace(policy["trace"])
    if not np.array_equal(policy["obs"], OBS) or not np.array_equal(
        policy["coef"], data["coef"]
    ):
        raise ValueError("Changed observation order or role fit")
    want, metrics = reference()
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
    for key, array in (
        ("choice", choice),
        ("physicalChoice", actual),
        ("physicalRole", picked),
        ("passed", restored),
    ):
        if not np.array_equal(policy[key], array):
            raise ValueError(f"Changed {key}")
    want.update(role=role, checks=checks)
    side = glass.requested(data, prior.EN, prior.KO, prior.tools)
    signs = glass.path_signs(data, prior.tools)
    latent = glass.archive.latent(count, signs, glass.archive.activation(count))
    joint = metrics["joint"]
    rate = glass.live.expected(choice, latent, side, joint.reshape(15, 6, 2, -1))
    metrics["rate"] = rate.reshape(3, 5, 6, 2, 21, 64)
    errors = {}
    for raw, expected in ((policy, want), (score, metrics)):
        for key, value in expected.items():
            diff = abs(audit.read(raw, key, value.shape) - value)
            if key == "role":
                diff = diff.reshape(2, 21, -1).max(-1)
            if key in ("rate", "joint"):
                diff = diff.max(-1)
            errors[key + "Error"] = diff
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect reversal forecast or outcome")
    return {
        **errors,
        "restored": restored,
        "maxError": np.asarray(worst),
        "checked": np.asarray(metrics["rate"].size),
        "decisions": np.asarray(choice.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(prior.src.DEST, PINS[7012])
    trained = io.load(audit.src.DEST, PINS[7009])
    dev = io.load(audit.panel.src.DEST, PINS[7000])
    if not np.array_equal(data["coef"], trained["coef"]) or not np.array_equal(
        data["weights"], dev["weights"]
    ):
        raise ValueError("Frozen calibration changed")
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    captures = [
        io.load(prior.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 7013)
    ]
    policy = io.load(src.DEST, PINS[7024])
    score = io.load(src.file(7025, "score"), PINS[7025])
    return {
        "run": 7026,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 7000, 7009, 7012, 7013, 7014, 7024, 7025)],
        "layout": "Integer latent-event counts and rational source-conditioned forecasts. Verify the two marker orientations and reset, decisions and physical replay on R7012, path accuracy, Brier loss, cost and ticket rates.",
    }, verify(data, count, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
