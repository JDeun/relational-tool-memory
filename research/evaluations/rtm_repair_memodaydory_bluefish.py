"""BLUEFISH. Exact memory for correcting one or both members of old pairs.

Histories contain action times hit signs, interleaved by tool. A replacement
command supplies an absolute new sign, without revealing the prior sign.
A deterministic state must give every permitted answer from that same state.
"""

import json
from fractions import Fraction as F
from itertools import product
from math import prod

N = 5
SIGNS = (-1, 1)
C = A = X = 1


def channel(observed, truth):
    # Marginalize the random action. The observation is action times hit.
    return sum(
        F(1, 2) * (F(7, 8) if u * observed == u * truth else F(1, 8)) for u in SIGNS
    )


def latent(world):
    # +x, -x, +w, -w in that order. A is agreement and B disagreement.
    for a, b in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        yield a, b, F(7 if a * b == world else 1, 16)


def emission(world):
    return {
        (i, j): sum(p * channel(i, a) * channel(j, b) for a, b, p in latent(world))
        for i, j in product(SIGNS, repeat=2)
    }


def target(world):
    # Condition on the sixth tool's observed A. No extra label noise at test.
    weights = {
        z: sum(p * channel(A, a) for a, b, p in latent(world) if X * b == z)
        for z in SIGNS
    }
    if sum(weights.values()) != F(1, 2):
        raise ArithmeticError("observation is not balanced")
    return 2 * weights[1]


def decision(j, n):
    """Independent closed form given j positive products in n pairs."""
    if not 0 <= j <= n:
        raise ValueError("invalid count")
    odds = F(7) * F(91, 37) ** (2 * j - n)
    posterior = odds / (1 + odds)
    positive = (1 + F(9, 16) * (2 * posterior - 1)) / 2
    return posterior, positive, 1 if positive >= F(1, 2) else -1


def histories(n):
    if n < 1:
        raise ValueError("expected at least one pair")
    return tuple(product(SIGNS, repeat=2 * n))


def products(history):
    return tuple(a * b for a, b in zip(history[::2], history[1::2], strict=True))


def posterior_check(rows, n):
    """Check all ordered observation words conditional on c=a=x=+1."""
    emits = {h: emission(h) for h in SIGNS}
    prob = {h: target(h) for h in SIGNS}
    prior = {h: F(7 if h == C else 1, 8) for h in SIGNS}
    mass = [F(0)] * (n + 1)
    for row in rows:
        pairs = tuple(zip(row[::2], row[1::2], strict=True))
        joint = {h: prior[h] * prod(emits[h][pair] for pair in pairs) for h in SIGNS}
        count = products(row).count(1)
        weight = sum(joint.values())
        posterior, p, choice = decision(count, n)
        if weight <= 0 or joint[1] != posterior * weight:
            raise ArithmeticError("support or posterior mismatch")
        if sum(joint[h] * prob[h] for h in SIGNS) != p * weight or p == F(1, 2):
            raise ArithmeticError("target probability or ambiguous choice")
        mass[count] += weight
    if sum(mass) != 1:
        raise ArithmeticError("incomplete conditional support")
    table = []
    for j, weight in enumerate(mass):
        posterior, p, choice = decision(j, n)
        table.append(
            {
                "k": j,
                "mass": str(weight),
                "world_plus": str(posterior),
                "target_plus": str(p),
                "action": choice,
            }
        )
    return table


def commands(n, first_only=False):
    return tuple(product(range(0, 2 * n, 2 if first_only else 1), SIGNS))


def replace(history, command):
    idx, new = command
    if not 0 <= idx < len(history) or new not in SIGNS:
        raise ValueError("invalid replacement")
    return history[:idx] + (new,) + history[idx + 1 :]


def signature(row):
    n = len(row) // 2
    return (
        sum(products(row)),
        *(sum(products(replace(row, cmd))) for cmd in commands(n, True)),
    )


def reconstruct(values):
    """S_i(s)=S-p_i+s*b_i. Compare two possible queries, never two purchases."""
    total = values[0]
    row = []
    for minus, plus in zip(values[1::2], values[2::2], strict=True):
        b = F(plus - minus, 2)
        p = total - F(plus + minus, 2)
        if b not in SIGNS or p not in SIGNS:
            raise ValueError("impossible signature")
        row.extend((int(p * b), int(b)))
    if sum(products(row)) != total:
        raise ValueError("inconsistent initial sum")
    return tuple(row)


def classify(keys):
    ids = {}
    return tuple(ids.setdefault(key, len(ids)) for key in keys)


def refine(outputs, edges):
    """Moore equivalence at depth d compares all commands of length <=d."""
    current = classify(outputs)
    sizes = [len(set(current))]
    if len(current) != len(edges) or not current or len({len(r) for r in edges}) != 1:
        raise ValueError("bad transition table")
    while True:
        updated = classify(
            (current[i], tuple(current[k] for k in successors))
            for i, successors in enumerate(edges)
        )
        if updated == current:
            return current, sizes
        sizes.append(len(set(updated)))
        current = updated


def reachable(edges):
    seen = {0}
    todo = [0]
    while todo:
        for s in edges[todo.pop()]:
            if s not in seen:
                todo.append(s)
                seen.add(s)
    return len(seen)


def distinguish(left, right, threshold):
    """Fix every coordinate except one difference, straddling the threshold."""
    n = len(left) // 2
    if not 1 <= threshold <= n or len(left) != len(right) or left == right:
        raise ValueError("one genuine difference and a nonconstant threshold required")
    free = next(j for j, (a, b) in enumerate(zip(left, right, strict=True)) if a != b)
    other = [i for i in range(n) if i != free // 2]
    commands = [(free ^ 1, 1)]
    for rank, i in enumerate(other):
        commands.extend(((2 * i, 1), (2 * i + 1, 1 if rank < threshold - 1 else -1)))
    return tuple(commands)


def analyze(n):
    rows = histories(n)
    posterior = posterior_check(rows, n)
    threshold = min(t["k"] for t in posterior if t["action"] > 0)
    if threshold <= 0 or any(
        t["action"] != (1 if t["k"] >= threshold else -1) for t in posterior
    ):
        raise ArithmeticError("nonconstant threshold required")
    positions = {row: j for j, row in enumerate(rows)}
    actions = [posterior[products(row).count(1)]["action"] for row in rows]
    alphabet = commands(n)
    edges = [tuple(positions[replace(row, cmd)] for cmd in alphabet) for row in rows]
    reached = reachable(edges)
    if reached != len(rows):
        raise ArithmeticError("unreachable assignments")
    classes, depth = refine(actions, edges)
    signatures = set()
    buckets = {}
    first_actions = set()
    for row in rows:
        seq = signature(row)
        if reconstruct(seq) != row:
            raise ArithmeticError("inverse failure")
        signatures.add(seq)
        buckets.setdefault(products(row), []).append(row)
        first_actions.add(tuple(posterior[(value + n) // 2]["action"] for value in seq))
    if len(signatures) != len(rows) or len(set(classes)) != len(rows):
        raise ArithmeticError("unexpected merger")
    pair = next(p for p in buckets if p.count(1) == threshold)
    left = buckets[pair][0]
    j = pair.index(1) * 2
    right = tuple(-x if i in (j, j + 1) else x for i, x in enumerate(left))
    cmd = (j, left[j])
    witness = []
    for row in (left, right):
        after = replace(row, cmd)
        witness.append(
            {
                "before": row,
                "sum": sum(products(after)),
                "action": actions[positions[after]],
            }
        )
    if (
        products(left) != products(right)
        or witness[0]["action"] == witness[1]["action"]
    ):
        raise ArithmeticError("counterexample failed")
    separate = distinguish(left, right, threshold)
    # A known sign flip differs from a command supplying an absolute value.
    masks = tuple(buckets)
    ix = {p: j for j, p in enumerate(masks)}
    flips = [tuple(ix[replace(p, (j, -p[j]))] for j in range(n)) for p in masks]
    _, flip_depth = refine([posterior[p.count(1)]["action"] for p in masks], flips)
    return {
        "pairs": n,
        "posterior": posterior,
        "threshold": threshold,
        "histories": len(rows),
        "reachable": reached,
        "commands": len(alphabet),
        "product_classes": len(masks),
        "histories_per_product": sorted({len(v) for v in buckets.values()}),
        "initial_sum_states": n + 1,
        "one_first_sum_states": len(signatures),
        "one_first_sum_bits": (len(signatures) - 1).bit_length(),
        "one_first_action_states": len(first_actions),
        "replacement_depth": depth,
        "replacement_states": depth[-1],
        "replacement_bits": (depth[-1] - 1).bit_length(),
        "known_flip_depth": flip_depth,
        "witness": {
            "products": pair,
            "command": cmd,
            "histories": witness,
            "general_separator": separate,
        },
        "separator_bound": 2 * n - 1,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "result": analyze(N),
                "proof": {
                    "support": "c=a=x=+1. Product success probability is 91/128 or 37/128 by world. Every ordered word has positive conditional mass.",
                    "one": "With current sum S and possible new sums L,U after replacing the first sign at i by -1,+1, the second sign is (U-L)/2 and the old product is S-(U+L)/2. Their product recovers the old first sign. A shared state must answer either command.",
                    "sequence": "Leave one differing coordinate untouched and set its partner to +1. Set exactly threshold-1 other pairs to product +1 and all remaining pairs to -1. The final decisions differ. Storing the observations meets the bound.",
                    "depth": "Index zero is the present decision. Each refinement adds one more allowed replacement. Commands use zero-based interleaved observation indices. Known flips use product states.",
                    "scope": "Fixed-length deterministic states with exact recovery and no external history. Inputs are noisy action times hit products. This excludes raw event records and acquisition costs.",
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
