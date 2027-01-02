"""R6984. Verify sequential checks by summing exact cost over latent histories."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_anchorage_policy as src
import rtm_repair_anchorkey_verify as binding
import rtm_repair_anchortrust_verify as tree
import rtm_repair_anchorway_verify as archive

io, PINS = src.io, src.PINS
DEST = src.file(6984, "verify")
NODES = list(product((-1, 0, 1, 2), repeat=4))
ROW = {state: j for j, state in enumerate(NODES)}
ROOT = ROW[(2, 2, 2, 2)]
DEN = 4 * tree.DEN


def worlds():
    """R6975 latent masks, with the stale prefix applied before observations."""
    mask = tree.histories()

    def stale(length):
        obs = tree.OBS.copy()
        obs[:, :length] *= -1
        index = np.ravel_multi_index((obs + 1).T, (3,) * 4)
        return mask[2][:, index]

    if not np.array_equal(stale(2), mask[5]):
        raise ValueError("Inconsistent switched path")
    other = (mask[0], mask[5], stale(1), stale(3), mask[4], mask[6], mask[1], mask[2])
    weights = np.stack([3 * mask[0] + mask[5], *(4 * x for x in other)])
    if not (weights.sum(-1) == DEN).all():
        raise ValueError("Lost observation probability")
    return weights


def conditional(weights):
    """Integer masses for each path, including histories a policy never visits."""
    out = []
    for node in NODES:
        state = np.asarray(node)
        keep = ((state == 2) | (tree.OBS == state)).all(1)
        p, q = weights[:, keep].sum(1).tolist()
        if min(p, q) <= 0:
            raise ValueError("Unreachable partial observation")
        out.append((p, q))
    return out


def solve(counts):
    """Bottom-up unnormalized Bayes loss avoids rounding conditional branch weights."""
    loss = np.empty((3, len(NODES)), object)
    action = np.full(loss.shape, -1, dtype=int)
    for k in sorted(range(len(NODES)), key=lambda i: NODES[i].count(2)):
        state = NODES[k]
        p, q = counts[k]
        size = p + q
        children = {}
        for j in range(3, -1, -1):
            if state[j] == 2:
                kids = [ROW[state[:j] + (v,) + state[j + 1 :]] for v in (-1, 0, 1)]
                if sum(sum(counts[i]) for i in kids) != size:
                    raise ValueError("Incomplete partition of histories")
                children[j] = kids
        for rule in range(3):
            # First candidate wins within tolerance: stop, then newest.
            options = {-1: Fraction(p * q, size)}
            if children:
                allowed = (children, [min(children)], [max(children)])[rule]
                for j in allowed:
                    options[j] = Fraction(size, 100) + sum(
                        loss[rule, i] for i in children[j]
                    )
            threshold = min(options.values()) + Fraction(size, 10**12)
            a = next(j for j, value in options.items() if value <= threshold)
            action[rule, k] = a
            loss[rule, k] = options[a]
    value = loss / np.array([sum(row) for row in counts], dtype=object)
    return value.astype(float), action


def trace(weights):
    design = conditional(weights[0])
    nominal = conditional(weights[1])
    value, action = solve(design)
    sequence = np.full((7, 81, 4), -1, dtype=int)
    h = np.empty((7, 81), object)
    for rule, j in np.ndindex(h.shape):
        state = [2] * 4
        for step in range(5):
            node = ROW[tuple(state)]
            p, q = (nominal if rule == 5 else design)[node]
            if rule < 3:
                pick = action[rule, node]
            elif rule == 3:
                pick = step if step < 4 else -1
            elif rule == 4:
                pick = 3 - step if step < 2 else -1
            elif rule == 5:
                pick = -1 if step == 4 or 20 * max(p, q) >= 19 * (p + q) else step
            else:
                pick = -1
            if pick == -1:
                h[rule, j] = Fraction(p - q, p + q)
                break
            if state[pick] != 2:
                raise ValueError("Repeated control")
            state[pick] = tree.OBS[j, pick]
            sequence[rule, j, step] = pick
    return value, action, sequence, h


def costs(weights, sequence, h):
    calls = 2 * np.count_nonzero(sequence >= 0, axis=2)
    check_count = weights.sum(1) @ calls.T
    # Squared probability error is ((path - h) / 2)^2.
    square = np.stack([((path - h) / 2) ** 2 for path in (1, -1)])
    squared = sum(weights[:, p].astype(object) @ square[p].T for p in (0, 1))
    brier = squared / (2 * DEN)
    risk = (squared + check_count.astype(object) * Fraction(1, 200)) / (2 * DEN)
    return {
        "calls": check_count / (2 * DEN),
        "brier": brier.astype(float),
        "risk": risk.astype(float),
    }


def votes(anchor, captures, grid):
    first = tree.actions(anchor, grid)
    second = np.stack([binding.decode(run, grid)[0] for run in captures])
    return np.concatenate((first, second), axis=1)


def expected(weights, h, grid, choice, latent, side):
    """Check all true setting pairs directly for each control posterior."""
    per_path = np.zeros((*choice.shape[:3], 2, 64))
    for order, strong, pos in np.ndindex(2, 2, 2):
        selected = choice[:, :, :, order, strong, pos]
        weak = (side != strong).astype(int)
        for target, state in enumerate(archive.replay.STATES):
            correct = np.where(selected == 0, 0.5, selected == state[weak, None])
            per_path += (
                np.einsum("mbgtz,pz->mbgpt", correct, latent[:, pos, :, target]) / 8
            )
    joint = np.zeros((9, 7, 2, len(grid)))
    for rule, index in np.ndindex(7, len(grid)):
        mask = h[rule] == grid[index]
        joint[:, rule, :, index] = weights[..., mask].sum(-1)
    if not (joint.sum(-1) == DEN).all():
        raise ValueError("Incomplete policy grid")
    return np.einsum("erpg,mbgpt->ermbt", joint / (2 * DEN), per_path)


def verify(old, count, anchor, captures, policy, score):
    weights = worlds()
    value, action, sequence, belief = trace(weights)
    for key, actual in (
        ("obs", tree.OBS),
        ("nodes", NODES),
        ("action", action),
        ("sequence", sequence),
    ):
        if not np.array_equal(policy[key], actual):
            raise ValueError(f"Incorrect {key} table")
    h = belief.astype(float)
    grid = np.unique(np.r_[h.ravel(), -1, 0, 1])
    raw = policy["grid"]
    if raw.ndim != 1 or not np.array_equal(
        raw, np.unique(np.r_[policy["h"].ravel(), -1, 0, 1])
    ):
        raise ValueError("Inconsistent frozen action grid")
    match = abs(raw[:, None] - grid) <= 1e-12
    if not (match.sum(1) == 1).all() or not match.any(0).all():
        raise ValueError("Missing or ambiguous belief")
    columns = match.argmax(1)
    choice = votes(anchor, captures, grid)
    if not np.array_equal(policy["choice"], choice[:, :, columns]):
        raise ValueError("Incorrect reader decisions")
    side = archive.requested(old)
    latent = archive.latent(count, archive.path_signs(old), archive.activation(count))
    rate = expected(weights, h, grid, choice, latent, side)
    metrics = costs(weights, sequence, belief)
    errors = {
        "rootError": abs(metrics["risk"][0, :3] - value[:, ROOT]),
    }
    for source, key, actual in (
        (policy, "h", h),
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
        raise ValueError("Sequential policy, cost or setting prediction mismatch")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "decisions": np.asarray(policy["choice"].size),
        "passed": np.asarray(True),
    }


def report():
    old = io.load(archive.src.DEST, PINS[6967])
    count = io.load(archive.law.DEST, PINS[6926])["count"]
    anchor = io.load(archive.src.file(6970, "policy"), PINS[6970])
    captures = [
        io.load(binding.src.file(n, name), PINS[n])
        for n, name in enumerate(("qwen", "gemma"), 6977)
    ]
    policy = io.load(src.file(6982, "policy"), PINS[6982])
    score = io.load(src.file(6983, "score"), PINS[6983])
    return {
        "run": 6984,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6967, 6970, 6977, 6978, 6982, 6983)],
        "layout": "Integer path masses, exact unnormalized losses on 256 states, individual control paths, reader decisions and latent setting enumeration. Root error compares Bellman risk to realized design risk. Checked counts individual ticket rates.",
    }, verify(old, count, anchor, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
