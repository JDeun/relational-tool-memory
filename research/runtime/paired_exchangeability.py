import json
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean


STATES = list(product((0, 1), repeat=11))
SETTINGS = [(1 / 8, 3 / 8, 1 / 16), (1 / 8, 3 / 8, 1 / 8), (3 / 8, 1 / 4, 1 / 8)]
SOURCE = Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-079.json"


def pair_codes(bits):
    return [2 * (u ^ v) + v for u, v in zip(bits[:10:2], bits[1:10:2])]


def estimate_joint(rows):
    counts = Counter(code ^ (2 * row["target"]) for row in rows for code in pair_codes(row["bits"]))
    last_errors = sum(row["target"] != row["bits"][-1] for row in rows)
    return [(counts[code] + 1) / (5 * len(rows) + 4) for code in range(4)], (last_errors + 1) / (len(rows) + 2)


def probability(bit, rate):
    return rate if bit else 1 - rate


def joint_law(setting, local, residual):
    shared = setting * (1 - local) + (1 - setting) * local
    pair = [0.] * 4
    for s, a, b in product((0, 1), repeat=3):
        code = 2 * (a ^ b) + (s ^ b)
        pair[code] += probability(s, shared) * probability(a, residual) * probability(b, residual)
    last = shared * (1 - residual) + (1 - shared) * residual
    assert math.isclose(sum(pair), 1.)
    assert math.isclose(sum(pair[2:]), 2 * residual * (1 - residual))
    return pair, last


def likelihood(counts, last, label, pair, last_rate):
    return probability(last ^ label, last_rate) * math.prod(
        pair[code ^ (2 * label)] ** n for code, n in enumerate(counts))


def posterior(counts, last, pair, last_rate):
    p0, p1 = (likelihood(counts, last, y, pair, last_rate) for y in (0, 1))
    return p1 / (p0 + p1)


def votes_only(pair_rate, last_rate):
    return [(1 - pair_rate) / 2] * 2 + [pair_rate / 2] * 2, last_rate


def evaluate(fixed, source_rows, direct_errors):
    assert len(fixed) == len(STATES) and all(0 <= p <= 1 for p in fixed)
    groups = defaultdict(list)
    for bits, p in zip(STATES, fixed):
        pairs = Counter(pair_codes(bits))
        counts = tuple(pairs[i] for i in range(4))
        groups[counts, bits[-1]].append(p)
    assert len(groups) == 112
    assert all(len(ps) == math.factorial(5) // math.prod(math.factorial(n) for n in counts)
               for (counts, _), ps in groups.items())
    output = []
    comparators = {f"direct_{name}": votes_only(*rates) for name, rates in direct_errors.items()}
    comparators["direct_joint"] = estimate_joint(source_rows)
    direct_names = list(comparators)
    for setting, local, residual in SETTINGS:
        law = joint_law(setting, local, residual)
        weights = {key: tuple(0.5 * likelihood(*key, y, *law) for y in (0, 1)) for key in groups}
        for y in (0, 1):
            assert math.isclose(sum(len(ps) * weights[key][y] for key, ps in groups.items()), 0.5)
        comparators["bayes"] = law
        policies = {name: {key: [posterior(*key, *params)] * len(ps) for key, ps in groups.items()}
                    for name, params in comparators.items()}
        policies["ordered"] = groups
        policies["averaged"] = {key: [mean(ps)] * len(ps) for key, ps in groups.items()}
        scores = {name: score(by_group, weights) for name, by_group in policies.items()}
        gain = scores["ordered"]["brier"] - scores["averaged"]["brier"]
        variance = sum(sum(weights[key]) * sum((p - mean(ps)) ** 2 for p in ps) for key, ps in groups.items())
        assert math.isclose(gain, 2 * variance, abs_tol=1e-13)
        assert all(entry["brier"] >= scores["bayes"]["brier"] - 1e-13 for entry in scores.values())
        output.append({"setting": setting, "local": local, "residual": residual, "scores": scores,
                       "gain": gain, "order_variance": variance,
                       "gap_to_best_direct": scores["averaged"]["brier"] - min(scores[name]["brier"] for name in direct_names)})
    kept = all(row["gain"] >= 0.005 for row in output if row["residual"] == 1 / 8)
    decision = kept and all(row["gap_to_best_direct"] <= 0.02 and
                            row["scores"]["averaged"]["coverage"] >= 0.25 and
                            row["scores"]["averaged"]["risk"] <= 0.10 for row in output)
    return {"groups": len(groups), "max_order_probability_range": max(max(ps) - min(ps) for ps in groups.values()),
            "conditions": output, "keep_averaging": kept, "keep_decision_path": decision}


def score(by_group, weights):
    brier = coverage = errors = close_brier = close_mass = 0.
    for key, estimates in by_group.items():
        w0, w1 = weights[key]
        close = sum(key[0][2:]) in (2, 3)
        for p in estimates:
            loss = 2 * (w0 * p**2 + w1 * (1 - p)**2)
            brier += loss
            if close:
                close_brier += loss
                close_mass += w0 + w1
            if p <= 0.10 or p >= 0.90:
                coverage += w0 + w1
                errors += w1 if p <= 0.10 else w0
    return {"brier": brier, "coverage": coverage, "risk": errors / coverage if coverage else None,
            "three_two_brier": close_brier / close_mass}


if __name__ == "__main__":
    original = json.load(sys.stdin)
    measured = json.loads(Path(sys.argv[1]).read_text())
    assert len(original["train"]) == 96 and len(original["calibration"]) == 64
    source_errors = json.loads(SOURCE.read_text())["direct_errors"]
    actual = evaluate(measured["probabilities"], [*original["train"], *original["calibration"]], source_errors)
    expected = measured["analysis"]
    # Round only for replay across Python versions with different summation.
    def rounded(value):
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rounded(item) for item in value]
        return round(value, 10) if isinstance(value, float) else value

    assert rounded(actual) == rounded(expected)
