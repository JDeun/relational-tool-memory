"""MAHSEER. A constructed correction example, not independent evidence.

A shared sign V has prior P(+)=3/4. The first U is fair, persistent with
transition correlation 1/2. W=UV is independent of V as an entire process.
All actions stay fixed. Removing one likelihood does not remove that time
step. Scores use the sign of E[U_last], choosing + in a tie.

The two calculations are (1) explicit joint path masses on U and V and
(2) filtering on W, propagating one signed numerator for each past time.
For old observation x and replacement y (zero denotes a missing report),
the ratio up to a constant at W_i=w is (1+a*y*w)/(1+a*x*w) = A+B*w. Conditional
on the terminal state, the ratio averages to A+B*m_i. Thus the old
terminal law and m_i suffice for this edit. The edited m_i is
(A*m_i+B)/(A+B*m_i). This permits reversal at the same index. Arbitrary
subsequent edits at other indices may need joint higher moments or replay.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod
from typing import NamedTuple

SIGNS = (1, -1)
STATES = tuple(product(SIGNS, repeat=2))
RHO = Q(1, 2)
STRENGTHS = (Q(1, 2), Q(1, 4), Q(1, 2), Q(1, 4), Q(1, 21))
FIXED = Q(117, 256)
CANDIDATES = ((1, -1, 1, -1, -1), (1, -1, -1, 1, -1))


class Summary(NamedTuple):
    law: tuple
    means: tuple
    evidence: Q


class Local(NamedTuple):
    law: tuple
    mean: tuple
    evidence: Q


def extract(full, i):
    return Local(full.law, full.means[i], full.evidence)


def decision(law):
    return 1 if sum(law[:2]) >= sum(law[2:]) else -1


def margin(law):
    return sum(p * u * v for p, (u, v) in zip(law, STATES, strict=True))


def latent(log, strengths):
    """Sum integer masses over the persistent device and all environment paths."""
    n = len(log)
    params = tuple(
        (a * x).as_integer_ratio() for x, a in zip(log, strengths, strict=True)
    )
    # A missing report has numerator and denominator 1, still one transition.
    den = 4 * 2 * 4 ** (n - 1) * prod(2 * b if x else 1 for x, b in params)
    weights = [0] * 4
    moments = [[0] * 4 for _ in range(n)]
    for v in SIGNS:
        for u in product(SIGNS, repeat=n):
            w = 3 if v == 1 else 1
            for i, (x, b) in enumerate(params):
                if i:
                    w *= 3 if u[i] == u[i - 1] else 1
                w *= b + x * u[i] * v
            j = STATES.index((u[-1], v))
            weights[j] += w
            for i, sign in enumerate(u):
                moments[i][j] += w * sign * v
    total = sum(weights)
    return Summary(
        tuple(Q(p, total) for p in weights),
        tuple(
            tuple(Q(m, p) for m, p in zip(row, weights, strict=True)) for row in moments
        ),
        Q(total, den),
    )


def forward(log, strengths):
    """Filter unnormalized joint moments E[1{W_t=w} W_i 1{records}]."""
    mass = {w: Q(1, 2) for w in SIGNS}
    memory = []
    for t, (x, a) in enumerate(zip(log, strengths, strict=True)):

        def update(vec, t=t, a=a, x=x):
            out = {}
            for w in SIGNS:
                prior = (
                    vec[w]
                    if not t
                    else sum(vec[z] * (1 + RHO * z * w) / 2 for z in SIGNS)
                )
                out[w] = prior * ((1 + a * x * w) / 2 if x else 1)
            return out

        mass = update(mass)
        memory = [update(row) for row in memory]
        memory.append({w: w * mass[w] for w in SIGNS})
    evidence = sum(mass.values())
    return Summary(
        tuple(mass[u * v] * Q(2 + v, 4) / evidence for u, v in STATES),
        tuple(tuple(row[u * v] / mass[u * v] for u, v in STATES) for row in memory),
        evidence,
    )


def replace(local, a, old, new):
    """Uses only the terminal law, moment at the queried index and old sign."""
    if old not in (-1, 0, 1) or new not in (-1, 0, 1) or not 0 < a < 1:
        raise ValueError("invalid correction")
    # Missing reports have likelihood 1 rather than 1/2.
    denom = (1 - (a * old) ** 2) * Q(1 + abs(new), 1 + abs(old))
    alpha = (1 - a * a * old * new) / denom
    beta = a * (new - old) / denom
    factors = tuple(alpha + beta * m for m in local.mean)
    weights = tuple(p * f for p, f in zip(local.law, factors, strict=True))
    total = sum(weights)
    return Local(
        tuple(w / total for w in weights),
        tuple((alpha * m + beta) / f for m, f in zip(local.mean, factors, strict=True)),
        local.evidence * total,
    )


def recover_constant(law, n, a):
    """Invert signed updates exactly where the new sign dominates the prior.

    From zero, |m|<=3/4 implies |rho*m|<=3/8 < 117/256. Updating with
    either sign gives |m'| <= (3/8+a)/(1+3*a/8) <= 3/4. Hence each
    posterior sign determines the last X. Exact rationals retain the
    earlier history in their magnitude. This is not a fixed-bit claim.
    """
    bound = Q(3, 4)
    z = RHO * bound
    if not z < a or (z + a) / (1 + z * a) > bound:
        raise ValueError("outside certified interval")
    m = margin(law)
    reversed_log = []
    for _ in range(n):
        x = 1 if m > 0 else -1
        reversed_log.append(x)
        m = (m - a * x) / (1 - a * x * m) / RHO
        assert abs(m) <= bound
    assert m == 0
    return tuple(reversed(reversed_log))


def audit(strengths, constant=False):
    n = len(strengths)
    groups = defaultdict(set)
    probability = defaultdict(Q)
    originals = set()
    witnesses = []
    counts = defaultdict(int)
    total = Q(0)
    for log in product(SIGNS, repeat=n):
        original = forward(log, strengths)
        assert original == latent(log, strengths)
        total += original.evidence
        originals.add(original.law)
        if constant:
            assert recover_constant(original.law, n, strengths[0]) == log
            counts["recovered_raw"] += 1
        for i, (x, a) in enumerate(zip(log, strengths, strict=True)):

            def check(y, i=i, log=log):
                revised = log[:i] + (y,) + log[i + 1 :]
                replay = forward(revised, strengths)
                assert replay == latent(revised, strengths)
                return extract(replay, i)

            before = extract(original, i)
            flipped = check(-x)
            removed = check(0)
            assert replace(before, a, x, -x) == flipped
            counts["flip"] += 1
            undone = replace(flipped, a, -x, x)
            assert undone == before
            counts["undo"] += 1
            assert replace(undone, a, x, -x) == flipped
            counts["redo"] += 1
            assert replace(before, a, x, 0) == replace(flipped, a, -x, 0) == removed
            counts["withdraw"] += 1
            assert replace(removed, a, 0, x) == before
            assert replace(removed, a, 0, -x) == flipped
            counts["restore_either"] += 1
            key = (i, x, original.law)
            groups[key].add(flipped.law)
            probability[key] += original.evidence / n
            if i == 1 and log in CANDIDATES:
                witnesses.append(
                    {
                        "log": log,
                        "law": before.law,
                        "mean_uv": margin(before.law),
                        "mean_past_uv_given_terminal": before.mean,
                        "edited_law": flipped.law,
                        "edited_mean_uv": margin(flipped.law),
                        "answer": decision(before.law),
                        "edited_answer": decision(flipped.law),
                    }
                )
    assert total == sum(probability.values()) == 1
    law_conflicts = [k for k, vs in groups.items() if len(vs) > 1]
    answer_conflicts = [
        k for k in law_conflicts if len(set(map(decision, groups[k]))) > 1
    ]
    one, two = witnesses
    if constant:
        assert not law_conflicts and len(originals) == 2**n
    else:
        assert one["law"] == two["law"] and one["mean_uv"] == -Q(1, 21)
        assert one["log"][1] == two["log"][1] == -1
        assert one["edited_mean_uv"] == -Q(9, 1949)
        assert two["edited_mean_uv"] == Q(7, 1613)
        assert one["edited_answer"] != two["edited_answer"] and answer_conflicts
    return {
        "strengths": strengths,
        "histories": 2**n,
        "distinct_terminal_laws": len(originals),
        "queries": n * 2**n,
        "groups_by_index_old_sign_and_law": len(groups),
        "conflicts_law": len(law_conflicts),
        "conflicts_answer": len(answer_conflicts),
        "ambiguous_law_mass_uniform_index": sum(
            (probability[k] for k in law_conflicts), Q(0)
        ),
        "ambiguous_answer_mass_uniform_index": sum(
            (probability[k] for k in answer_conflicts), Q(0)
        ),
        "checks": dict(counts),
        "prespecified_pair": witnesses,
    }


def main():
    report = {
        "scope": __doc__,
        "constant_proof": recover_constant.__doc__,
        "state_order_U_V": STATES,
        "rho": RHO,
        "p_V_positive": Q(3, 4),
        "variable": audit(STRENGTHS),
        "constant": audit((FIXED,) * 5, True),
    }
    print(
        json.dumps(
            report, sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )


if __name__ == "__main__":
    main()
