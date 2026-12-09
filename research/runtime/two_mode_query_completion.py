import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import torch

from m4_fit_torch import projected_fit
from two_mode_factorized import brier, initial, probabilities, verify_or_print


def expected_bits(hidden, held, query, mask):
    support = [((hidden ^ held) >> channel & 1) ^ direction for channel in range(2) for direction in range(2)]
    target = (hidden.bit_count() ^ (query & mask).bit_count()) & 1
    return support, target


def training_counts(held, mask, rates, domain="rtm/two-mode/095/data"):
    seen = [query for query in range(4) if query != held]
    episodes = []
    counts = torch.zeros((16, 4, 2), dtype=torch.float64)
    for i in range(3072):
        draw = hashlib.sha256(f"{domain}/{held}/{i}".encode()).digest()
        hidden = (draw[0] & 1) | ((draw[1] & 1) << 1)
        query = seen[i % 3]
        support, target = expected_bits(hidden, held, query, mask)
        pattern = sum((bit ^ (draw[2 + j] < rates[j // 2] * 16)) << j for j, bit in enumerate(support))
        target ^= draw[6] < rates[2] * 16
        episodes.append([pattern, query, target])
        counts[pattern, query, target] += 1
    assert counts.sum(dim=(0, 2)).tolist() == [0 if q == held else 1024 for q in range(4)]
    digest = hashlib.sha256(json.dumps(episodes, separators=(",", ":")).encode()).hexdigest()
    return counts, digest


def exact_distribution(held, mask, rates, patterns):
    noise = [rate / 16 for rate in rates]
    weights = torch.zeros((16, 2), dtype=torch.float64)
    for hidden in range(4):
        support, target = expected_bits(hidden, held, held, mask)
        for i, pattern in enumerate(patterns):
            mass = 0.25
            for j, (actual, expected) in enumerate(zip(pattern, support, strict=True)):
                mass *= 1 - noise[j // 2] if actual == expected else noise[j // 2]
            weights[i, target] += mass * (1 - noise[2])
            weights[i, target ^ 1] += mass * noise[2]
    assert weights.sum() == 1 and (weights > 0).all()
    posterior = weights / weights.sum(dim=1, keepdim=True)
    oracle = brier(posterior, weights) - 3e-8
    assert abs(oracle - (brier(posterior.flip(1), weights.flip(1)) - 3e-8)) < 1e-14
    return weights, oracle


def complete_query(table, held):
    result = table.clone()
    denominator = table[8 + (held ^ 3)].item()
    product = table[8 + (held ^ 1)] * table[8 + (held ^ 2)]
    gain = 0.0
    if abs(denominator) >= 0.05:
        raw = (product / denominator).item()
        gain = min(25.0, max(-25.0, raw))
        if gain == raw:
            assert abs(gain * denominator - product.item()) < 1e-12
    result[8 + held] = gain
    return result, denominator, gain


def experiment():
    started = time.monotonic()
    patterns = [[n >> i & 1 for i in range(4)] for n in range(16)]
    signals = (2 * torch.tensor(patterns, dtype=torch.float64).reshape(-1, 2, 2)) - 1
    worlds = [(1, (1, 2, 1)), (3, (2, 1, 2)), (2, (1, 3, 1)), (0, (3, 1, 2))]
    arms = ("bilinear", "queryTable", "completion")
    results = []
    for held, (mask, rates) in enumerate(worlds):
        counts, digest = training_counts(held, mask, rates)
        noise_conditions = [list(rates), [rate + 1 for rate in rates]]
        distributions = [exact_distribution(held, mask, condition, patterns) for condition in noise_conditions]
        rows = []
        for seed in (11, 23, 47):
            fits = {}
            for arm in arms[:2]:
                def loss(params):
                    p = probabilities(params, signals, arm)
                    return -(counts * p.log()).sum() / 3072 + 0.00005 * params.square().mean()

                fits[arm] = projected_fit(initial(seed, "rtm/two-mode/095/init"), {"forward": 1, "gradient": 2}, 5504, loss)

            joint, table = (torch.tensor(fits[arm]["params"], dtype=torch.float64) for arm in arms[:2])
            completed, denominator, gain = complete_query(table, held)
            forecasts = [probabilities(params, signals, arm) for params, arm in
                         ((joint, "bilinear"), (table, "queryTable"), (completed, "queryTable"))]
            seen = [i for i in range(4) if i != held]
            assert torch.equal(forecasts[1][:, seen], forecasts[2][:, seen])
            scores = []
            for weights, _ in distributions:
                score = {arm: brier(p[:, held], weights) for p, arm in zip(forecasts, arms, strict=True)}
                wrong_world = brier(forecasts[2][:, held], weights.flip(1))
                paired = (score["completion"] + wrong_world) / 2
                assert paired >= 0.5 - 1e-14
                scores.append({**score, "oppositeWorld": wrong_world, "paired": paired})
            rows.append({"seed": seed, "denominator": denominator, "gain": gain, "scores": scores,
                         "training": {arm: fit["training"] for arm, fit in fits.items()}})
        results.append({"held": held, "mask": mask, "trainDigest": digest, "noiseSixteenths": noise_conditions,
                        "oracle": [oracle for _, oracle in distributions], "runs": rows})

    by_condition = [[row["scores"][i] for world in results for row in world["runs"]] for i in range(2)]
    all_scores = {arm: [score[arm] for group in by_condition for score in group] for arm in arms}
    summary = {arm: {"aboveHalf": sum(value > 0.5 for value in all_scores[arm]), "max": max(all_scores[arm]),
                     "medians": [median(row[arm] for row in group) for group in by_condition]} for arm in arms}
    candidate, joint = summary["completion"], summary["bilinear"]
    keep = (candidate["aboveHalf"] < joint["aboveHalf"] and joint["max"] - candidate["max"] >= 0.05
            and all(a - b <= 0.02 for a, b in zip(candidate["medians"], joint["medians"], strict=True)))
    assert time.monotonic() - started <= 60
    return {"run": "095", "keepCompletion": keep, "summary": summary, "worlds": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    verify_or_print(experiment(), parser.parse_args().verify)
