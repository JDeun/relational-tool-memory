"""STINGRAY. Distinguish population contrasts from unobserved paired outcomes."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm

S = (-1, 1)
FEE = Q(1, 16)
MODES = ("common", "independent", "opposite")
SAMPLES = (32, 128)


def action_pair(x, w, c, z):
    v = x if z < 0 else w
    return (c, v), (1, x)


def probability(context, action):
    x, w, c, z = context
    a, b = action
    u = c * a
    v = x if z < 0 else w
    return Q(17 + 2 * u + (7 + 3 * u) * b * v, 32)


def joint(p, q, same, mode):
    """Keys are candidate and reference hits, in that order."""
    if mode not in MODES or not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("invalid coupling")
    if same and p != q:
        raise ValueError("same trajectory cannot have different rates")
    if same or mode == "common":
        both = min(p, q)
    elif mode == "independent":
        both = p * q
    else:
        both = max(Q(), p + q - 1)
    return {(1, 1): both, (1, 0): p - both, (0, 1): q - both, (0, 0): 1 - p - q + both}


def grid(p, q, same, mode):
    """Independent finite-uniform check with strict integer thresholds."""
    if (p * 32).denominator != 1 or (q * 32).denominator != 1:
        raise ValueError("off grid")
    left, right = int(p * 32), int(q * 32)
    counts = dict.fromkeys(product((0, 1), repeat=2), 0)
    for u, v in product(range(32), repeat=2):
        other = (
            u if same or mode == "common" else (v if mode == "independent" else 31 - u)
        )
        counts[int(u < left), int(other < right)] += 1
    return {key: Q(mass, 1024) for key, mass in counts.items()}


def iid(n, won, lost):
    """Convolve the one-event marginal across independent initial events."""
    if n < 1 or won < 0 or lost < 0 or won + lost > 1:
        raise ValueError("invalid trial law")
    scale = lcm(won.denominator, lost.denominator)
    pos, neg = int(scale * won), int(scale * lost)
    zero = scale - pos - neg
    polynomial = [1]
    for _ in range(n):
        nxt = [0] * (len(polynomial) + 2)
        for j, m in enumerate(polynomial):
            nxt[j] += m * neg
            nxt[j + 1] += m * zero
            nxt[j + 2] += m * pos
        polynomial = nxt
    # Coefficient n+d has paired hit difference d. Recount the lower tail by
    # the number of nonzero differences and the number of wins among these.
    denominator = scale**n
    if sum(polynomial) != denominator:
        raise ArithmeticError("polynomial mass")
    reverse = sum(polynomial[:n])
    tie = polynomial[n]
    negative = equal = 0
    for k in range(n + 1):
        factor = comb(n, k) * zero ** (n - k)
        for i in range(k // 2 + 1):
            mass = factor * comb(k, i) * pos**i * neg ** (k - i)
            if 2 * i == k:
                equal += mass
            else:
                negative += mass
    if (negative, equal) != (reverse, tie):
        raise ArithmeticError("multinomial tail")
    return {
        "reverse": Q(reverse, denominator),
        "tie": Q(tie, denominator),
        "reverse_or_tie": Q(reverse + tie, denominator),
        "positive": Q(sum(polynomial[n + 1 :]), denominator),
    }


def observable(joint_law):
    """Full conditional law of either single policy's observed hit."""
    return tuple(
        sum(v for outcome, v in joint_law.items() if outcome[i] == s)
        for i in (0, 1)
        for s in (0, 1)
    )


def context_row(context):
    left, right = action_pair(*context)
    p, q = probability(context, left), probability(context, right)
    same = left == right
    fee = FEE * (int(left[0] > 0) - int(right[0] > 0))
    laws = {m: joint(p, q, same, m) for m in MODES}
    if len({observable(law) for law in laws.values()}) != 1:
        raise ArithmeticError("observed distribution changed")
    for mode, law in laws.items():
        if law != grid(p, q, same, mode):
            raise ArithmeticError("joint grid")
        if observable(law) != (1 - p, p, 1 - q, q):
            raise ArithmeticError("wrong marginals")
    # If only the reference outcome is observed, bound a candidate-only hit
    # on its failure, or a candidate-only miss on its success. Never impute it.
    fixed = [v[1, 0] / (1 - q) for v in laws.values()]
    lost = [v[0, 1] / q for v in laws.values()]
    row = {
        "candidate_action": left,
        "reference_action": right,
        "same": same,
        "candidate_hit": p,
        "reference_hit": q,
        "fee_gap": fee,
        "fix_given_reference_miss": [min(fixed), max(fixed)],
        "loss_given_reference_hit": [min(lost), max(lost)],
    }
    return row, laws


def describe(pair, net):
    hits = pair[1, 1] + pair[1, 0]
    reference = pair[1, 1] + pair[0, 1]
    fixed, lost = pair[1, 0], pair[0, 1]
    gap = hits - reference
    if sum(pair.values()) != 1 or sum(net.values()) != 1 or gap != fixed - lost:
        raise ArithmeticError("marginal mismatch")
    if gap <= 0:
        raise ArithmeticError("reference orientation")
    value = sum(d * p for d, p in net.items())
    return {
        "candidate_hit": hits,
        "reference_hit": reference,
        "hit_gap": gap,
        "fixed": fixed,
        "lost": lost,
        "both": pair[1, 1],
        "neither": pair[0, 0],
        "hit_gap_variance": fixed + lost - gap**2,
        "net_gap": value,
        "net_gap_variance": sum((d - value) ** 2 * p for d, p in net.items()),
        "iid": {n: iid(n, fixed, lost) for n in SAMPLES},
    }


def study():
    pairs = {m: defaultdict(Q) for m in MODES}
    net = {m: defaultdict(Q) for m in MODES}
    contexts = {}
    weight = Q(1, 16)
    lower = upper = same = left_fee = right_fee = Q()
    for context in product(S, repeat=4):
        row, laws = context_row(context)
        contexts["".join("+" if s == 1 else "-" for s in context)] = row
        left_fee += weight * FEE * int(row["candidate_action"][0] == 1)
        right_fee += weight * FEE * int(row["reference_action"][0] == 1)
        p, q = row["candidate_hit"], row["reference_hit"]
        if row["same"]:
            same += weight
        else:
            lower += weight * max(0, p - q)
            upper += weight * min(p, 1 - q)
        for m, values in laws.items():
            for (i, j), v in values.items():
                pairs[m][i, j] += weight * v
                net[m][i - j - row["fee_gap"]] += weight * v
    results = {m: describe(pairs[m], net[m]) for m in MODES}
    common = results["common"]
    gap = common["hit_gap"]
    for row in results.values():
        if row["hit_gap"] != gap or row["net_gap"] != gap - left_fee + right_fee:
            raise ArithmeticError("coupling changed policy value")
    if lower != common["fixed"] or upper != results["opposite"]["fixed"]:
        raise ArithmeticError("non-sharp endpoint")
    quantities = (
        "fixed",
        "lost",
        "hit_gap",
        "hit_gap_variance",
        "net_gap",
        "net_gap_variance",
    )
    bounds = {k: [common[k], results["opposite"][k]] for k in quantities}
    if bounds["lost"] != [lower - gap, upper - gap]:
        raise ArithmeticError("paired identity")
    return {
        "context_order": "x,w,c,z",
        "contexts": contexts,
        "same_action_mass": same,
        "candidate_fee": left_fee,
        "reference_fee": right_fee,
        "candidate_net": common["candidate_hit"] - left_fee,
        "reference_net": common["reference_hit"] - right_fee,
        "modes": results,
        "bounds": bounds,
        "observable_laws_per_context": 1,
        "missing_outcome_imputed": False,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
        )
    )
