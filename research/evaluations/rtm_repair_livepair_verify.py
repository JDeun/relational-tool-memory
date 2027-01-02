"""R6987. Audit mixed-cost acquisition using integer history counts and exact risk."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_anchorage_verify as old
import rtm_repair_livepair_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6987, "verify")
COST = (2, 2, 2, 2, 4, 4)
OBS = np.array(list(product((-1, 0, 1), repeat=6)))
# A live control has 19 correct, 15 silent and 1 reversed case in 35.
DEN = 10 * old.DEN * 35**2


def spent(state):
    return sum(c for c, x in zip(COST, state, strict=True) if x != 2)


NODES = [s for s in product((-1, 0, 1, 2), repeat=6) if spent(s) <= 8]
ROW = {s: i for i, s in enumerate(NODES)}
ROOT = ROW[(2,) * 6]


def worlds():
    """Keep paths separate until after conditioning on the observed prefix."""
    prior = old.worlds()
    inverted = prior[6]
    clean = prior[7]
    if not np.array_equal(clean, inverted[::-1]):
        raise ValueError("Historical observations distinguish a simultaneous reversal")
    design = 6 * prior[0] + 2 * prior[4] + 2 * inverted
    base = np.stack(
        [
            design,
            *(10 * row for row in prior),
            10 * inverted,
            10 * inverted,
            5 * (clean + inverted),
        ]
    )
    live = np.tile(np.array([1, 15, 19]), (13, 1))
    live[10] = [20, 15, 0]
    live[11] = [0, 35, 0]
    fresh = np.stack([live, live[:, ::-1]], axis=1)
    pair = fresh[..., :, None] * fresh[..., None, :]
    counts = (base[..., None] * pair.reshape(13, 2, 1, 9)).reshape(13, 2, 729)
    history = counts.reshape(13, 2, 81, 9).sum(-1)
    if not (counts.sum(-1) == DEN).all() or not np.array_equal(
        history[12, 0], history[12, 1]
    ):
        raise ValueError("Inconsistent normalization or lost inversion symmetry")
    return counts


def conditional(weights):
    """Compute exact subpopulation sizes by enumerating compatible future outcomes."""
    result = []
    for node in NODES:
        mask = ((np.array(node) == 2) | (np.array(node) == OBS)).all(1)
        p, q = weights[:, mask].sum(1).tolist()
        if min(p, q) <= 0:
            raise ValueError("Unreachable partial observation in the design")
        result.append((p, q))
    return result


def solve(counts):
    """Multiply every risk by the node size to sum children without division."""
    loss = np.empty((3, len(NODES)), dtype=object)
    action = np.full(loss.shape, -1, dtype=int)
    for k in sorted(range(len(NODES)), key=lambda j: -spent(NODES[j])):
        state = NODES[k]
        p, q = counts[k]
        size = p + q
        children = {}
        for j in range(5, -1, -1):
            if state[j] != 2 or spent(state) + COST[j] > 8:
                continue
            kids = [ROW[state[:j] + (v,) + state[j + 1 :]] for v in (-1, 0, 1)]
            if any(sum(counts[c][i] for c in kids) != counts[k][i] for i in (0, 1)):
                raise ValueError("Invalid history partition")
            children[j] = kids
        for rule in range(3):
            options = {-1: Fraction(p * q, size)}
            for j, kids in children.items():
                if (rule == 1 and j >= 4) or (rule == 2 and j < 4):
                    continue
                options[j] = Fraction(size * COST[j], 200) + sum(
                    loss[rule, c] for c in kids
                )
            threshold = min(options.values()) + Fraction(size, 10**12)
            pick = next(j for j, risk in options.items() if risk <= threshold)
            action[rule, k] = pick
            loss[rule, k] = options[pick]
    value = loss / np.array([sum(row) for row in counts], dtype=object)
    return value.astype(float), action


def trace(weights):
    counts = conditional(weights[0])
    value, action = solve(counts)
    sequence = np.full((7, len(OBS), 4), -1, dtype=int)
    h = np.zeros((7, len(OBS)), object)
    # The reference policy has its own prior and observes only history.
    previous = weights[1:10].reshape(9, 2, 81, 9).sum(-1)
    _, _, old_sequence, old_h = old.trace(previous)
    sequence[5] = np.repeat(old_sequence[0], 9, axis=0)
    h[5] = np.repeat(old_h[0], 9)
    sequence[3, :, :3] = (3, 2, 5)
    sequence[4, :, :2] = (5, 4)
    for rule in (0, 1, 2, 3, 4, 6):
        for i, obs in enumerate(OBS):
            state = [2] * 6
            for step in range(4):
                if rule < 3:
                    sequence[rule, i, step] = action[rule, ROW[tuple(state)]]
                pick = sequence[rule, i, step]
                if pick == -1:
                    break
                if state[pick] != 2:
                    raise ValueError("Repeated check")
                state[pick] = obs[pick]
            p, q = counts[ROW[tuple(state)]]
            h[rule, i] = Fraction(p - q, p + q)
    return value, action, sequence, h


def aggregate(weights, sequence, belief):
    """Accumulate exact counts by final posterior before computing risks."""
    calls = np.array((*COST, 0))[sequence].sum(-1)
    if calls.max() > 8:
        raise ValueError("Too many observations")
    # Even 8 observations under both paths give at most 16 * DEN (< 2**47).
    cost = weights.sum(1) @ calls.T
    grid = np.unique(np.r_[belief.ravel(), Fraction(-1), Fraction(0), Fraction(1)])
    grouped = np.zeros((13, 7, 2, len(grid)), dtype=np.int64)
    for rule in range(7):
        for k, h in enumerate(grid):
            grouped[:, rule, :, k] = weights[:, :, belief[rule] == h].sum(-1)
    if not (grouped.sum(-1) == DEN).all():
        raise ValueError("Missing posterior outcomes")
    squared = sum(
        grouped[:, :, p].astype(object) @ (((sign - grid) / 2) ** 2)
        for p, sign in enumerate((1, -1))
    )
    risk = (squared + cost.astype(object) * Fraction(1, 200)) / (2 * DEN)
    metrics = {
        "calls": cost / (2 * DEN),
        "brier": (squared / (2 * DEN)).astype(float),
        "risk": risk.astype(float),
    }
    return metrics, grid.astype(float), grouped / (2 * DEN)


def expected(choice, latent, side, joint):
    """Score the hidden target signs under both true paths before mixing beliefs."""
    per_path = np.zeros((*choice.shape[:3], 2, 64))
    for order, strong, pos in np.ndindex(2, 2, 2):
        selected = choice[:, :, :, order, strong, pos]
        weak = (side != strong).astype(int)
        for target, state in enumerate(old.archive.replay.STATES):
            correct = np.where(selected == 0, 0.5, selected == state[weak, None])
            per_path += (
                np.einsum("mbgtz,pz->mbgpt", correct, latent[:, pos, :, target]) / 8
            )
    return np.einsum("erpg,mbgpt->ermbt", joint, per_path)


def verify(data, count, anchor, captures, policy, score):
    weights = worlds()
    value, action, sequence, belief = trace(weights)
    for key, actual in (
        ("obs", OBS),
        ("nodes", NODES),
        ("action", action),
        ("sequence", sequence),
    ):
        if not np.array_equal(policy[key], actual):
            raise ValueError(f"Incorrect {key} table")
    metrics, grid, joint = aggregate(weights, sequence, belief)
    raw = policy["grid"]
    if raw.ndim != 1 or not np.array_equal(
        raw, np.unique(np.r_[policy["h"].ravel(), -1, 0, 1])
    ):
        raise ValueError("Invalid frozen grid")
    match = abs(raw[:, None] - grid) <= 1e-12
    if not (match.sum(1) == 1).all() or not match.any(0).all():
        raise ValueError("Missing or ambiguous posterior")
    columns = match.argmax(1)
    choice = old.votes(anchor, captures, grid)
    if not np.array_equal(policy["choice"], choice[:, :, columns]):
        raise ValueError("Wrong reader decisions")
    side = old.archive.requested(data)
    latent = old.archive.latent(
        count, old.archive.path_signs(data), old.archive.activation(count)
    )
    rate = expected(choice, latent, side, joint)
    errors = {"rootError": abs(metrics["risk"][0, :3] - value[:, ROOT])}
    for source, key, actual in (
        (policy, "h", belief.astype(float)),
        (policy, "value", value),
        (policy, "grid", grid[columns]),
        (score, "mass", weights / DEN),
        (score, "rate", rate),
        *((score, k, x) for k, x in metrics.items()),
    ):
        got = source[key]
        if got.shape != actual.shape or not np.isfinite(got).all():
            raise ValueError(f"Malformed {key} table")
        diff = abs(got - actual)
        errors[key + "Error"] = (
            diff.max(-1) if key in ("mass", "rate", "value", "h") else diff
        )
    worst = max(item.max() for item in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Sequential acquisition, risk or forecast mismatch")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "decisions": np.asarray(policy["choice"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(old.archive.src.DEST, PINS[6967])
    count = io.load(old.archive.law.DEST, PINS[6926])["count"]
    anchor = io.load(old.archive.src.file(6970, "policy"), PINS[6970])
    captures = [
        io.load(old.binding.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 6977)
    ]
    policy = io.load(src.file(6985, "policy"), PINS[6985])
    score = io.load(src.file(6986, "score"), PINS[6986])
    return {
        "run": 6987,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6977, 6978, 6985, 6986)],
        "layout": "Integer observation masses, exact acquisition loss, history reversal symmetry and all decisions by posterior. Root error checks realized design risk against optimal loss. Checked counts individual ticket rates.",
    }, verify(data, count, anchor, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
