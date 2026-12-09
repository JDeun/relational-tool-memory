import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import monotonic

from paired_exchangeability import STATES, joint_law, pair_codes, probability


ROW_COUNT = 160
TYPES = (0, 0, 1, 1, 1)
CONDITIONS = [(1 / 8, 3 / 8, (1 / 16, 1 / 4)), (3 / 8, 1 / 4, (1 / 8, 5 / 16)),
              (1 / 8, 3 / 8, (1 / 8, 1 / 8))]
LAST_RESIDUAL = 1 / 8
ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-081.json"


def flip(row, position, signal, rate):
    digest = hashlib.sha256(f"rtm-082-source/{row}/{position}/{signal}".encode()).digest()
    return int(int.from_bytes(digest[:8], "big") < rate * 2**64)


def generate_source():
    setting, local, residual = CONDITIONS[0]
    rows = []
    for row in range(ROW_COUNT):
        y = row % 2
        codes = []
        for position, kind in enumerate(TYPES):
            shared = flip(row, position, "setting", setting) ^ flip(row, position, "local", local)
            support = flip(row, position, "support", residual[kind])
            probe = flip(row, position, "probe", residual[kind])
            codes.append(2 * (y ^ support ^ probe) + (shared ^ probe))
        last = y ^ flip(row, 5, "setting", setting) ^ flip(row, 5, "local", local)
        rows.append((tuple(codes), last ^ flip(row, 5, "support", LAST_RESIDUAL), y))
    return rows


def fitted_laws(rows):
    counts = [Counter(), Counter()]
    last_errors = 0
    for codes, last, y in rows:
        for code, kind in zip(codes, TYPES):
            counts[kind][code ^ (2 * y)] += 1
        last_errors += last ^ y
    assert [sum(masses.values()) for masses in counts] == [2 * ROW_COUNT, 3 * ROW_COUNT]

    def smoothed(masses):
        return tuple((masses[code] + 1) / (sum(masses.values()) + 4) for code in range(4))

    pair = tuple(smoothed(masses) for masses in counts)
    pooled = smoothed(counts[0] + counts[1])
    return pair, (pooled, pooled), (last_errors + 1) / (len(rows) + 2)


def masses(pair, last_rate, states):
    return [tuple(0.5 * probability(last ^ y, last_rate) * math.prod(
        pair[kind][code ^ (2 * y)] for kind, code in zip(TYPES, codes)) for y in (0, 1))
            for codes, last in states]


def untyped_groups(states):
    groups = defaultdict(list)
    for i, (codes, last) in enumerate(states):
        groups[tuple(sorted(codes)), last].append(i)
    assert len(groups) == 112
    return groups.values()


def posterior(weights):
    return [p1 / (p0 + p1) for p0, p1 in weights]


def marginalize(weights, groups):
    result = [None] * len(weights)
    for indices in groups:
        p0, p1 = (math.fsum(weights[i][y] for i in indices) for y in (0, 1))
        for i in indices:
            result[i] = p1 / (p0 + p1)
    assert all(p is not None for p in result)
    return result


def score(probabilities, weights):
    assert len(probabilities) == len(weights)
    brier = math.fsum(2 * (p0 * p * p + p1 * (1 - p) * (1 - p)) for p, (p0, p1) in zip(probabilities, weights))
    accepted = [(p0 + p1, p1 if p <= 0.10 else p0) for p, (p0, p1) in zip(probabilities, weights)
                if p <= 0.10 or p >= 0.90]
    coverage = math.fsum(p for p, _ in accepted)
    return {"brier": brier, "coverage": coverage,
            "risk": math.fsum(p for _, p in accepted) / coverage if coverage else None}


def main():
    started = monotonic()
    archive_bytes = ARCHIVE.read_bytes()
    archive = json.loads(archive_bytes)
    assert archive["run"] == "081" and len(archive["probabilities"]) == len(STATES)
    states = [(pair_codes(bits), bits[-1]) for bits in STATES]
    groups = untyped_groups(states)
    qwen = [None] * len(STATES)
    for indices in groups:
        average = mean(archive["probabilities"][i] for i in indices)
        for i in indices:
            qwen[i] = average
    rows = generate_source()
    pair, pooled, last_rate = fitted_laws(rows)
    typed_weights = masses(pair, last_rate, states)
    typed = posterior(typed_weights)
    pooled_iid = posterior(masses(pooled, last_rate, states))
    pooled_exact = marginalize(typed_weights, groups)
    stale = posterior(masses(pair[::-1], last_rate, states))

    # The caller provides the observation's asserted revision and the current relation revision.
    def resolve(relation_revision, current_revision, typed_predictions):
        return typed_predictions if relation_revision == current_revision else pooled_exact

    mismatch = resolve(1, 2, stale)
    corrected = resolve(2, 2, typed)
    assert mismatch == pooled_exact and corrected == typed and stale != corrected
    all_conditions = []
    for setting, local, residual in CONDITIONS:
        true_pair = [joint_law(setting, local, typed_residual)[0] for typed_residual in residual]
        last = joint_law(setting, local, LAST_RESIDUAL)[1]
        weights = masses(true_pair, last, states)
        assert all(math.isclose(math.fsum(row[y] for row in weights), 0.5) for y in (0, 1))
        bayes_typed = posterior(weights)
        bayes_untyped = marginalize(weights, groups)
        policies = {"typed": typed, "pooled_iid": pooled_iid, "pooled_exact": pooled_exact, "qwen_081": qwen,
                    "stale": stale, "mismatch_detected": mismatch, "corrected": corrected,
                    "bayes_typed": bayes_typed, "bayes_untyped": bayes_untyped}
        scores = {name: score(p, weights) for name, p in policies.items()}
        bound = scores["bayes_untyped"]["brier"] - scores["bayes_typed"]["brier"]
        variance = math.fsum(2 * (p - q) * (p - q) * (p0 + p1)
                             for p, q, (p0, p1) in zip(bayes_typed, bayes_untyped, weights))
        assert math.isclose(bound, variance, abs_tol=1e-12)
        best_untyped = min(scores[name]["brier"] for name in ("pooled_iid", "pooled_exact", "qwen_081"))
        all_conditions.append({"setting": setting, "local": local, "pair_residuals": residual, "scores": scores,
                               "information_value": bound, "learned_gain": best_untyped - scores["typed"]["brier"]})
    assert abs(all_conditions[2]["information_value"]) <= 1e-12
    passed = all(row["learned_gain"] >= minimum and row["scores"]["typed"]["coverage"] >= 0.25 and
                 row["scores"]["typed"]["risk"] <= 0.10 for row, minimum in zip(all_conditions, (0.02, 0.01)))
    assert monotonic() - started <= 30
    print(json.dumps({"run": "082", "source_rows": ROW_COUNT, "source_reads": 11 * ROW_COUNT, "states": len(states),
                      "source_sha256": hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(),
                      "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(), "fitted_pair": pair,
                      "fitted_last": last_rate, "conditions": all_conditions, "keep_typed": passed}, indent=2))


if __name__ == "__main__":
    main()
