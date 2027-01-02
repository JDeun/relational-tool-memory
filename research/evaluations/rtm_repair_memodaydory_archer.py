"""ARCHER. Population decision ceiling, separate from all fitting and evaluation."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb

SIGNS = (-1, 1)
N = 5
AGREE = Q(91, 128)  # (1 + (3/4)*(2*7/8-1)^2)/2
TRANSFER = Q(9, 16)  # (3/4)*(2*7/8-1)
BETA = Q(11, 20)  # sign of xa(m + beta*c), also valid with four intact pairs


def sign(value):
    return int(value > 0) - int(value < 0)


def posterior(n, k, c):
    """Posterior mean of H and probability of this ordered product sequence given c."""
    if not 0 <= k <= n or c not in SIGNS:
        raise ValueError("invalid history")
    up = (4 + 3 * c) * AGREE**k * (1 - AGREE) ** (n - k) / 8
    down = (4 - 3 * c) * (1 - AGREE) ** k * AGREE ** (n - k) / 8
    return (up - down) / (up + down), up + down


def decision(n, k, c, a, x):
    mean, _ = posterior(n, k, c)
    margin = x * a * TRANSFER * mean
    return sign(margin), (1 + abs(margin)) / 2


def interval(n):
    """Strict bounds on beta in sign(m + beta*c) from the finite support."""
    lower, upper = [], []
    for k, c in product(range(n + 1), SIGNS):
        side, _ = decision(n, k, c, 1, 1)
        if not side:
            raise ArithmeticError("posterior tie")
        (lower if c * side > 0 else upper).append(-c * Q(2 * k - n, n))
    return max(lower), min(upper)


def latent(h):
    """Marginalize random actions and observed hit signs, keeping true B."""
    pair, new = defaultdict(Q), defaultdict(Q)
    weights = {1: (7, 7, 1, 1), -1: (1, 1, 7, 7)}[h]
    for (a, b), weight in zip(((1, 1), (-1, -1), (1, -1), (-1, 1)), weights):
        for u, v, i, j in product(SIGNS, repeat=4):
            # u,v are uniform actions, i,j are independent probe noises.
            p = Q(weight * (7 if i > 0 else 1) * (7 if j > 0 else 1), 16 * 4 * 64)
            y, z = u * (u * a * i), v * (v * b * j)
            pair[y, z] += p
            new[y, b] += p
    if sum(pair.values()) != 1 or sum(new.values()) != 1:
        raise ArithmeticError("latent mass")
    for y in SIGNS:
        if pair[y, y] != pair[-y, -y] or pair[y, -y] != pair[-y, y]:
            raise ArithmeticError("pair depends on more than the product")
        if sum(pair[y, z] for z in SIGNS) != Q(1, 2) or sum(
            pair[z, y] for z in SIGNS
        ) != Q(1, 2):
            raise ArithmeticError("incomplete pair remains informative")
    return pair, new


def replay(observations, law):
    """Each pair can have one missing component. No imputation is used."""
    out = Q(1)
    for left, right in observations:
        out *= sum(
            p
            for (u, v), p in law.items()
            if (left is None or u == left) and (right is None or v == right)
        )
    return out


def audit_edits(word, laws):
    # A complete pair has equal probability under both orientations at a
    # fixed product. Use one representative and check both edited positions.
    pairs = [(1, z) for z in word]
    old = {h: replay(pairs, laws[h][0]) for h in SIGNS}
    k = word.count(1)
    edits = []
    for i, j in product(range(N), range(2)):
        for mode in ("flip", "withdraw"):
            values = list(pairs[i])
            values[j] = -values[j] if mode == "flip" else None
            revised = pairs.copy()
            revised[i] = tuple(values)
            n = N - int(mode == "withdraw")
            new_k = k - int(word[i] == 1) + int(mode == "flip" and word[i] == -1)
            likelihood = {h: replay(revised, laws[h][0]) for h in SIGNS}
            for c in SIGNS:
                mu, mass = posterior(n, new_k, c)
                weights = {h: likelihood[h] * Q(7 if h == c else 1, 8) for h in SIGNS}
                total = sum(weights.values())
                if total * 2**N != mass or (weights[1] - weights[-1]) / total != mu:
                    raise ArithmeticError("edit replay")
            revised[i] = pairs[i]
            if any(replay(revised, laws[h][0]) != old[h] for h in SIGNS):
                raise ArithmeticError("restoration")
            edits.append((mode, n, new_k))
    return edits


def study():
    laws = {h: latent(h) for h in SIGNS}
    ranges = {str(n): interval(n) for n in (N, N - 1)}
    if any(not lo < BETA < hi for lo, hi in ranges.values()):
        raise ArithmeticError("linear certificate")
    table = {}
    hits = defaultdict(Q)
    errors = defaultdict(Q)
    changed = {"flip": defaultdict(Q), "withdraw": defaultdict(Q)}
    total = Q()
    for word in product(SIGNS, repeat=N):
        k = word.count(1)
        path = {h: replay([(1, z) for z in word], laws[h][0]) * 2**N for h in SIGNS}
        edits = audit_edits(word, laws)
        for c, a, x in product(SIGNS, repeat=3):
            # Sum over latent worlds before choosing, retaining the two target
            # masses. The factors 1/2 for c and x are both in the denominator.
            joint = {
                target: sum(
                    Q(7 if h == c else 1, 32) * path[h] * laws[h][1][a, target * x]
                    for h in SIGNS
                )
                for target in SIGNS
            }
            mass = sum(joint.values())
            total += mass
            mean, likelihood = posterior(N, k, c)
            action, rate = decision(N, k, c, a, x)
            if (
                mass != likelihood / 8
                or joint[action] != mass * rate
                or rate <= Q(1, 2)
            ):
                raise ArithmeticError("ordered latent expansion")
            table[k, c, a, x] = {
                "k": k,
                "c": c,
                "a": a,
                "x": x,
                "mean_H": mean,
                "probability": mass * comb(N, k),
                "action": action,
                "hits": rate,
            }
            m = Q(2 * k - N, N)
            choices = {
                "optimal": action,
                "m": x * a * sign(m),
                "c": x * a * c,
                "linear": x * a * sign(m + BETA * c),
            }
            for method, pick in choices.items():
                hits[method] += joint[pick]
                errors[method] += mass * (pick != action)
            for mode, n, revised in edits:
                pick, _ = decision(n, revised, c, a, x)
                # Edits are uniform perturbations of the old ten reports.
                # Score against the original target, without changing the world.
                out = changed[mode]
                out["action_change"] += mass * (pick != action) / (2 * N)
                out["hits_original_target"] += joint[pick] / (2 * N)
                if pick != action:
                    out["fixed"] += joint[pick] / (2 * N)
                    out["lost"] += joint[action] / (2 * N)
    if total != 1 or sum(row["probability"] for row in table.values()) != 1:
        raise ArithmeticError("population mass")
    if errors["linear"] or hits["optimal"] != hits["linear"]:
        raise ArithmeticError("linear signs")
    for out in changed.values():
        if out["fixed"] + out["lost"] != out["action_change"] or (
            hits["optimal"] + out["fixed"] - out["lost"] != out["hits_original_target"]
        ):
            raise ArithmeticError("edit accounting")
    return {
        "hits": hits,
        "disagree_with_optimal": errors,
        "linear_beta": BETA,
        "strict_beta_intervals": ranges,
        "edits": changed,
        "prior_checks": 2 * N + 1,
        "eligible_edit_positions": 2 * N,
        "ordered_cells_checked": 2**N * 8,
        "rows": [table[index] for index in sorted(table)],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
