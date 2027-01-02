"""R6963. Independently enumerate probes, transfer faults and latent targets."""

from fractions import Fraction
from math import comb, lcm

import numpy as np
import rtm_repair_canary_verify as replay
import rtm_repair_echo_law as law
import rtm_repair_probequality_law as src
import rtm_repair_relaytest_data as data_src
import rtm_repair_relaytest_verify as tickets

io, PINS = data_src.io, data_src.PINS
DEST = src.file(6963, "verify")
WORLDS = ((1, Fraction(29, 50)), (Fraction(2, 5), 1), (Fraction(2, 5), 1))
PANEL = (2, 6, 1820, 2, 2, 2, 64, 2)


def normalize(values):
    total = int(values.sum())
    if not total:
        raise ValueError("Impossible observation")
    return [Fraction(int(x), total) for x in values]


def enumerate_law(count):
    """Keep the true and received signs separate through both observations."""
    if count.shape != (2, 4, 4, 2) or count.dtype.kind not in "iu" or (count < 0).any():
        raise ValueError("Invalid target counts")
    # At an old agreement, leakage means a negative intervention response.
    old = [normalize(row) for row in count[:, :, 3, ::-1].sum(1)]
    marginal = [(a + b) / 2 for a, b in zip(*old, strict=True)]
    targets = [[normalize(count[c, :, j].sum(1)) for j in (1, 2)] for c in (0, 1)]
    pair = np.full((3, 3, 3), Fraction(0), object)
    mass = np.full((3, 2, 2, 4), Fraction(0), object)
    for world, (t, s) in enumerate(WORLDS):
        transfer = [
            [int(raw == z) * t + (1 - t) * marginal[z] for z in (0, 1)]
            for raw in (0, 1)
        ]
        for first, raw, z in np.ndindex(2, 2, 2):
            p = old[first][raw] * transfer[raw][z] / 2
            # Distinct records at the same instant share the cause only.
            # A repeated record shares the original sign, and C also
            # recycles the first delivered sign, including any error.
            for z2 in (0, 1):
                repeat = int(z == z2) if world == 2 else transfer[raw][z2]
                pair[world, 2, z + z2] += p * repeat
                for raw2 in (0, 1):
                    pair[world, 1, z + z2] += p * old[first][raw2] * transfer[raw2][z2]
            for current in (0, 1):
                w = p * (s if current != first else 1 - s)
                for raw2, z2 in np.ndindex(2, 2):
                    pair[world, 0, z + z2] += (
                        w * old[current][raw2] * transfer[raw2][z2]
                    )
                # Current observations are a disagreement in actual sign
                # coordinates. No second intervention is available here.
                for u, target in np.ndindex(2, 4):
                    mass[world, u, z, target] += w * targets[current][u][target]
    if not (pair.sum(2) == 1).all() or not (mass.sum((2, 3)) == 1).all():
        raise ValueError("Invalid probe or target mass")
    return pair, mass.astype(float)


def histories(counts, pair):
    """Use common integer denominators for competing pilot likelihoods."""
    if (
        counts.shape != (606, 3)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not np.array_equal(counts.sum(1), np.repeat([8, 32], [45, 561]))
        or len(np.unique(counts, axis=0)) != 606
    ):
        raise ValueError("Missing pilot histories")
    weights = np.zeros((3, 2, 3, 606))
    post = np.empty((3, 606))
    for design in range(3):
        row = pair[:, design]
        den = lcm(*(v.denominator for v in row.flat))
        cell = [[int(x * den) for x in world] for world in row]
        for i, (a, b, c) in enumerate(counts.tolist()):
            n = a + b + c
            numerators = [x**a * y**b * z**c for x, y, z in cell]
            total = sum(numerators[:2])
            if not total:
                raise ValueError("No probability under A or B")
            post[design, i] = numerators[1] / total
            ways = comb(n, a) * comb(n - a, b)
            weights[:, int(n == 32), design, i] = [
                v * ways / den**n for v in numerators
            ]
    np.testing.assert_allclose(weights.sum(-1), 1.0, rtol=0, atol=1e-13)
    pick = np.where(abs(post - 0.5) <= 1e-12, 0.5, post > 0.5)
    return weights, post, (weights * pick).sum(-1)


def expected(choice, side, mass, weights):
    if (
        choice.shape != PANEL
        or side.shape != (64,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Bad decisions or requested side")
    # Cache hits by world, observed strong polarity, receipt, requested
    # role and action. A tie gets half credit under every latent target.
    values = np.array([-1, 0, 1])
    hit = np.where(values == 0, 0.5, replay.STATES[:, :, None] == values)
    table = np.einsum("wuzt,tra->wuzra", mass, hit)
    result = np.zeros((2, 6, 3, 2, 3, 64))
    for design in range(3):
        for start in range(0, 606, 64):
            end = min(start + 64, 606)
            block = choice[:, :, design * 606 + start : design * 606 + end]
            if not np.isin(block, values).all():
                raise ValueError("Invalid pilot decisions")
            for order, strong, u in np.ndindex(2, 2, 2):
                role = (side != strong).astype(int)
                action = block[:, :, :, order, strong, u].astype(np.int8) + 1
                for world in range(3):
                    per_ticket = sum(
                        table[world, u, z, role, action[..., z]] for z in (0, 1)
                    )
                    result[:, :, world, :, design] += (
                        np.einsum(
                            "mrht,sh->mrst",
                            per_ticket,
                            weights[world, :, design, start:end],
                        )
                        / 8
                    )
    return result


def verify(data, count, recorded, policy, score):
    side, _ = tickets.requested(data)
    pattern, mass = enumerate_law(count)
    weights, post, select = histories(policy["counts"], pattern)
    rate = expected(policy["choice"], side, mass, weights)

    def error(source, key, values):
        actual = source[key]
        if values.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError(f"Bad {key} panel")
        return abs(values - actual)

    rates = error(score, "rate", rate)
    cells = error(recorded, "pattern", pattern.astype(float))
    posterior = error(policy, "post", post)
    selection = error(score, "selectB", select)
    worst = max(x.max() for x in (rates, cells, posterior, selection))
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Probe quality or latent replay mismatch")
    return {
        "rateError": rates.max(-1),
        "patternError": cells,
        "postError": posterior.max(-1),
        "selectError": selection,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    count = io.load(law.DEST, PINS[6926])["count"]
    data = io.load(data_src.DEST, PINS[6948])
    recorded = io.load(src.file(6960, "law"), PINS[6960])
    policy = io.load(src.file(6961, "policy"), PINS[6961])
    score = io.load(src.file(6962, "score"), PINS[6962])
    return {
        "run": 6963,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6960, 6961, 6962)],
        "layout": "Enumerated actual interventions and transfer errors for each design. Reconstructed posterior with integer likelihoods under A and B only. Checked counts individual ticket rates under three actual latent worlds.",
    }, verify(data, count, recorded, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
