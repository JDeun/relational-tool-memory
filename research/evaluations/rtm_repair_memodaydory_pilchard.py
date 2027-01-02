"""PILCHARD. Correct multiple reports using a binary reverse Markov chain.

W=UV is independent of V as a process: a common sign flip preserves the
fair initial law and each symmetric transition. All local likelihoods
depend only on W. An exact terminal W law therefore gives the full current
(U,V) distribution. Reported summaries below condition on W_last=+1,-1.

For selected indices i<j, E[W_i | W_j,D]=a+b W_j. The path posterior is
still Markov after conditioning on local reports. Thus m_i^s=a+b m_j^s
for either terminal sign s. Every positive-correlation transition has
positive determinant, as do strictly positive diagonal likelihoods and
normalizations. Their product gives b>0 on every gap. Starting with
m_last^+ - m_last^- = 2, every required denominator is positive. This
recovers reverse kernels between the edited indices and the terminal time
without seeing unedited reports. Keeping all means supports future edits
elsewhere. All operations are equally available to direct computation.
"""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod
from typing import NamedTuple

SIGNS = (1, -1)
A = (Q(1, 3), Q(2, 5), Q(1, 4), Q(3, 7), Q(1, 5), Q(4, 9))


class State(NamedTuple):
    plus: Q
    means: tuple

    def joint(self):
        """Order (U,V) = (++,+-,-+,--)."""
        return tuple(
            (self.plus if u == v else 1 - self.plus) * Q(2 + v, 4)
            for u, v in product(SIGNS, repeat=2)
        )

    def prediction(self):
        return 1 if sum(self.joint()[:2]) >= Q(1, 2) else -1

    def project(self, indices):
        return State(self.plus, tuple(self.means[i] for i in indices))


def latent(log, strengths):
    """Independent integer expansion over all U paths and V, rho=2/3."""
    n = len(log)
    params = tuple(
        (x * a).as_integer_ratio() for x, a in zip(log, strengths, strict=True)
    )
    denominator = 8 * 6 ** (n - 1) * prod(2 * d for _, d in params)
    joint = [0] * 4
    mass = [0, 0]
    signed = [[0, 0] for _ in log]
    for v in SIGNS:
        for u in product(SIGNS, repeat=n):
            weight = 3 if v == 1 else 1
            for t, (x, d) in enumerate(params):
                if t:
                    weight *= 5 if u[t] == u[t - 1] else 1
                weight *= d + x * u[t] * v
            joint[2 * (u[-1] < 0) + (v < 0)] += weight
            k = int(u[-1] != v)
            mass[k] += weight
            for row, sign in zip(signed, u, strict=True):
                row[k] += weight * sign * v
    total = sum(mass)
    state = State(
        Q(mass[0], total), tuple((Q(a, mass[0]), Q(b, mass[1])) for a, b in signed)
    )
    assert state.joint() == tuple(Q(w, total) for w in joint)
    return state, Q(total, denominator)


def kernel(earlier, later):
    """Return P(earlier=+ | later=s, D) in sign order."""
    gap = later[0] - later[1]
    if gap <= 0:
        raise ValueError("terminal contrast does not identify the reverse kernel")
    slope = (earlier[0] - earlier[1]) / gap
    intercept = earlier[0] - slope * later[0]
    probs = tuple((1 + intercept + slope * w) / 2 for w in SIGNS)
    if not 0 < probs[1] < probs[0] < 1:
        raise ValueError("nonpositive or nonpersistent transition")
    return probs


def flip(state, signed):
    """signed[i] is old x_i * a_i on edited entries, zero elsewhere.

    Pass the likelihood ratios forward through reverse kernels, saving
    renormalized kernels. Propagate new conditional means backwards.
    Return the new summary and ratio of record probabilities.
    """
    if len(state.means) != len(signed) or state.means[-1] != (1, -1):
        raise ValueError("aligned inputs ending at terminal time required")
    ratio = (Q(1), Q(1))
    edges = []
    for i, x in enumerate(signed):
        if i:
            probs = kernel(state.means[i - 1], state.means[i])
            prev = tuple(p * ratio[0] for p in probs)
            ratio = tuple(prev[j] + (1 - p) * ratio[1] for j, p in enumerate(probs))
            edges.append(tuple(2 * prev[j] / ratio[j] - 1 for j in range(2)))
        if x:
            f = (1 - x) / (1 + x)
            ratio = ratio[0] * f, ratio[1] / f
    plus = state.plus * ratio[0]
    normalizer = plus + (1 - state.plus) * ratio[1]
    means = [(Q(1), Q(-1))]
    for p, q in reversed(edges):
        means.append(tuple((p + q + (p - q) * m) / 2 for m in means[-1]))
    return State(plus / normalizer, tuple(reversed(means))), normalizer


def check(k, records, strengths):
    n = len(strengths)
    count = changed = same_law = 0
    for log, (original, prob) in records.items():
        for indices in combinations(range(n), k):
            alternate = tuple(-x if t in indices else x for t, x in enumerate(log))
            target, new_prob = records[alternate]
            signed = tuple(
                x * strengths[t] if t in indices else Q(0) for t, x in enumerate(log)
            )
            revised, ratio = flip(original, signed)
            assert revised == target and ratio * prob == new_prob
            sparse = indices if indices[-1] == n - 1 else indices + (n - 1,)
            local, factor = flip(
                original.project(sparse), tuple(signed[t] for t in sparse)
            )
            assert local == target.project(sparse) and factor == ratio
            restored, back = flip(revised, tuple(-x for x in signed))
            assert restored == original and back * ratio == 1
            redo, again = flip(restored, signed)
            assert redo == revised and again == ratio
            changed += revised.prediction() != original.prediction()
            same_law += revised.joint() == original.joint()
            count += 1
    assert count == 2**n * comb(n, k)
    return {
        "positions": k,
        "edits": count,
        "projected_edits": count,
        "undo": count,
        "redo": count,
        "predictions_changed": changed,
        "same_joint": same_law,
        "mismatches": 0,
    }


def parity(z, edits):
    """Independent fair signs. Each preceding site has a (+,-) report pair."""
    if z not in SIGNS or not set(edits) <= {0, 1}:
        raise ValueError("unknown parity observation or edit")
    mass = [0, 0]
    signed = [[0, 0] for _ in range(3)]
    cross = [0, 0]
    for a, b, c in product(SIGNS, repeat=3):
        weight = 2 + z * a * b * c
        for i, w in enumerate((a, b)):
            positive = -1 if i in edits else 1
            weight *= (2 + positive * w) * (2 - w)
        j = int(c < 0)
        mass[j] += weight
        cross[j] += weight * a * b
        for row, w in zip(signed, (a, b, c), strict=True):
            row[j] += weight * w

    def cond(row):
        return tuple(Q(w, m) for w, m in zip(row, mass, strict=True))

    return State(Q(mass[0], sum(mass)), tuple(map(cond, signed))), cond(cross)


def counterexample():
    examples = []
    for z in SIGNS:
        before, joint = parity(z, ())
        after, _ = parity(z, (0, 1))
        singles = [parity(z, (i,))[0].plus for i in range(2)]
        assert singles == [before.plus] * 2
        assert joint == (Q(z, 2), Q(-z, 2))
        assert 2 * after.plus - 1 == Q(8 * z, 25)
        examples.append(
            {
                "z": z,
                "before": before._asdict(),
                "conditional_pair": joint,
                "single_edit_plus": singles,
                "after": after._asdict(),
                "terminal_mean_after": 2 * after.plus - 1,
            }
        )
    assert examples[0]["before"] == examples[1]["before"]
    assert examples[0]["terminal_mean_after"] > 0 > examples[1]["terminal_mean_after"]
    return examples


def main():
    records = {log: latent(log, A) for log in product(SIGNS, repeat=len(A))}
    assert sum(p for _, p in records.values()) == 1
    gap = min(a - b for state, _ in records.values() for a, b in state.means)
    assert gap > 0
    results = [check(k, records, A) for k in (2, 3)]
    report = {
        "proof": __doc__,
        "rho": Q(2, 3),
        "strengths": A,
        "histories": len(records),
        "latent_paths_per_history": 2 ** (len(A) + 1),
        "minimum_terminal_contrast": gap,
        "checks": results,
        "total_edits": sum(row["edits"] for row in results),
        "parity_counterexample": counterexample(),
    }
    print(
        json.dumps(
            report, sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )


if __name__ == "__main__":
    main()
