import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import prod
from pathlib import Path
from time import monotonic

import torch

from qwen_channel_interaction import HELD, MASK
from qwen_physical_readout import decoder_job, physical_rows
from two_mode_factorized import verify_or_print
from two_mode_query_completion import expected_bits


PROFILES = {
    "symmetric": (2, 2, 2, 2, 1),
    "moderate": (1, 5, 2, 4, 1),
    "reversed": (5, 1, 4, 2, 1),
    "wide": (1, 7, 1, 7, 1),
}
DOMAIN = "rtm/two-mode/133"
PATTERNS = [tuple(i >> j & 1 for j in range(4)) for i in range(16)]
CONTRASTS = [(a - b, c - d) for a, b, c, d in PATTERNS]
ROLE_ORDER = (0, 1, 2, 3, 4)
REVERSED_DIRECTIONS = (1, 0, 3, 2, 4)
PROBES = 256
EPISODES = 2048


def known_input_errors(tool, profile, rates, *, domain=DOMAIN):
    errors = [0] * len(rates)
    evidence = sha256()
    for role, rate in enumerate(rates):
        for i in range(PROBES):
            draw = sha256(f"{domain}/probe/{profile}/{tool}/{role}/{i}".encode()).digest()
            expected = i & 1
            reverses_option = int(draw[0] < rate * 16)
            observed = decoder_job(tool, expected, draw[1:])(reverses_option)
            assert observed == expected ^ reverses_option
            errors[role] += observed != expected
            evidence.update(bytes((role, expected, observed)))
    return errors, evidence.hexdigest()


def joint_table(rates):
    full = []
    summary = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for observed, contrast in zip(PATTERNS, CONTRASTS, strict=True):
        row = [Fraction(0), Fraction(0)]
        for hidden in range(4):
            support, label = expected_bits(hidden, HELD, HELD, MASK)
            weight = Fraction(1, 4) * prod(
                rate if actual != expected else 1 - rate
                for actual, expected, rate in zip(observed, support, rates[:4], strict=True)
            )
            row[label] += weight * (1 - rates[4])
            row[1 - label] += weight * rates[4]
        full.append(row)
        for label, mass in enumerate(row):
            summary[contrast][label] += mass
    assert sum(map(sum, full)) == sum(map(sum, summary.values())) == 1
    return full, summary


def bayes_brier(table):
    return sum(2 * no * yes / (no + yes) for no, yes in table)


def failure_probability(table):
    return [yes / (no + yes) for no, yes in table]


def composed_forecast(rates):
    # In the held query, a hidden state with both support bits zero fixes the XOR phase.
    _, label_at_zero = expected_bits(HELD, HELD, HELD, MASK)
    phase = 1 - 2 * label_at_zero
    features, probabilities = [], []
    for observed in PATTERNS:
        means = []
        for left in (0, 2):
            first, second = observed[left:left + 2]
            a, b = rates[left:left + 2]
            likelihood_zero = (a if first else 1 - a) * (1 - b if second else b)
            likelihood_one = (1 - a if first else a) * (b if second else 1 - b)
            means.append((likelihood_zero - likelihood_one) / (likelihood_zero + likelihood_one))
        interaction = prod(means)
        features.append([*means, interaction])
        probabilities.append((1 - phase * (1 - 2 * rates[4]) * interaction) / 2)
    return features, probabilities


def score_condition(tool, profile, rates, seed):
    counts, probe_digest = known_input_errors(tool, profile, rates)
    calibration = tuple(Fraction(errors + 1, PROBES + 2) for errors in counts)
    rows, data = physical_rows(tool, rates, f"{DOMAIN}/evaluation/{profile}", episode_count=EPISODES)
    clean, dirty, reread, target = rows.T
    assert torch.equal(reread, clean) and torch.equal(dirty, clean ^ 1)

    known_full, known_summary = joint_table(tuple(Fraction(rate, 16) for rate in rates))
    floor_full = bayes_brier(known_full)
    floor_summary = bayes_brier(known_summary.values())
    oracle_gap = floor_summary - floor_full
    direct_table, summary = joint_table(calibration)
    direct = failure_probability(direct_table)
    pooled = failure_probability([summary[contrast] for contrast in CONTRASTS])
    clean_features, active = composed_forecast(tuple(calibration[i] for i in ROLE_ORDER))
    _, stale = composed_forecast(tuple(calibration[i] for i in REVERSED_DIRECTIONS))
    # Replay the corrected binding from the same source counts and read the revised data row.
    _, revised = composed_forecast(tuple(Fraction(counts[i] + 1, PROBES + 2) for i in ROLE_ORDER))
    reference_error = max(abs(p - q) for p, q in zip(active, direct, strict=True))
    revised_error = max(abs(p - q) for p, q in zip(revised, direct, strict=True))

    def evaluate(probabilities, patterns):
        return torch.tensor([float(p) for p in probabilities], dtype=torch.float64)[patterns]

    values = {
        "directional": evaluate(active, clean),
        "direct": evaluate(direct, clean),
        "summary": evaluate(pooled, clean),
        "wrongBinding": evaluate(stale, clean),
        "rebound": evaluate(revised, clean),
        "wrongRecord": evaluate(active, dirty),
        "reread": evaluate(revised, reread),
        "trueRateOracle": evaluate(failure_probability(known_full), clean),
    }
    loss = {name: 2 * (value - target).square() for name, value in values.items()}
    brier = {name: value.mean().item() for name, value in loss.items()}
    samples = torch.randint(EPISODES, (2000, EPISODES), generator=torch.Generator().manual_seed(seed))

    def improvement(worse, better):
        difference = loss[worse] - loss[better]
        return {"mean": difference.mean().item(),
                "lower95": difference[samples].mean(dim=1).kthvalue(100).values.item()}

    summary_gain = improvement("summary", "directional")
    binding_gain = improvement("wrongBinding", "rebound")
    restore_error = (values["direct"] - values["reread"]).abs().max().item()
    if profile == "symmetric":
        keep = oracle_gap == 0 and summary_gain["mean"] >= -0.01
    else:
        keep = (oracle_gap >= Fraction(4, 100)
                and summary_gain["mean"] >= 0.025 and summary_gain["lower95"] > 0
                and binding_gain["mean"] >= 0.02 and binding_gain["lower95"] > 0)
    return {
        "tool": tool, "profile": profile, **data,
        "calibrationCalls": PROBES * len(rates), "calibrationDigest": probe_digest, "errorCounts": counts,
        "estimatedNoise": [float(r) for r in calibration],
        "exactBayesBrier": {"full": float(floor_full), "summary": float(floor_summary), "gap": str(oracle_gap)},
        "patternFeatures": [[float(feature) for feature in row] for row in clean_features],
        "summaryGain": summary_gain, "bindingGain": binding_gain, "brier": brier,
        "changedBindingPatterns": sum(p != q for p, q in zip(active, stale, strict=True)),
        "referenceError": float(reference_error), "revisedBindingError": float(revised_error),
        "rereadError": restore_error,
        "keep": keep and max(reference_error, revised_error, restore_error) <= 1e-12,
    }


def experiment():
    torch.set_num_threads(4)
    started = monotonic()
    tests = [(tool, profile, rates) for tool in ("compression", "csv") for profile, rates in PROFILES.items()]
    conditions = [score_condition(tool, profile, rates, 13311 + i)
                  for i, (tool, profile, rates) in enumerate(tests)]
    calls = sum(row["calls"] + row["calibrationCalls"] for row in conditions)
    assert calls == 108544
    assert monotonic() - started <= 90
    return {"run": "133", "totalDecoderCalls": calls, "conditions": conditions,
            "keep": all(condition["keep"] for condition in conditions)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
