"""Train matched internal readers for exactly the evidence of the R541 control."""

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import torch

import rtm_current_route_control as trial
import rtm_route_recency_preflight as recency
from rtm_model.memory import Observation, RelationMemory
from rtm_model.qwen import PersistentRTM

PATTERNS = tuple((bits[:5], bits[5]) for bits in product((0, 1), repeat=6))
DESCRIPTORS = (*recency.DESCRIPTORS, (*recency.CAPABILITY, 0, 1, 1))


def reduced(pattern):
    readings, control = pattern
    return trial.key(readings[:4], readings[4], control)


def training_data(populations):
    # The exact generator is invariant to permutations of the two observations within each era.
    groups = defaultdict(list)
    for pattern in PATTERNS:
        groups[reduced(pattern)].append(pattern)
    targets = trial.calibrate(populations, (0, 1, 2, 3))
    weights = defaultdict(Fraction)
    for regime, rows in populations.items():
        share = trial.TRAINING_STEADY if regime == "steadyRecent" else 1 - trial.TRAINING_STEADY
        for observed, _, mass in rows:
            weights[observed] += mass * share
    probabilities = {pattern: targets[reduced(pattern)] for pattern in PATTERNS}
    frequency = {pattern: weights[reduced(pattern)] / len(groups[reduced(pattern)]) for pattern in PATTERNS}
    assert sum(frequency.values()) == 1
    return probabilities, frequency


def read_after_correction(reader):
    initial, wrong, restored = [], [], []
    for pattern in PATTERNS:
        past, control = pattern
        records = tuple(Observation(f"control-evidence-{i}", f"provider-check-{i}", descriptor, outcome, "intervention")
                        for i, (descriptor, outcome) in enumerate(zip(DESCRIPTORS, (*past, control), strict=True)))
        reader.memory.restore(records, 1)
        probability, = reader.memory.predict([recency.QUERY])
        reader.correct(replace(records[-1], rejected=1 - control))
        erroneous_probability, = reader.memory.predict([recency.QUERY])
        revision = reader.correct(records[-1])
        recovered, = reader.memory.predict([recency.QUERY])
        assert revision == 3 and recovered == probability and reader.memory.observations == records
        initial.append(probability)
        wrong.append(erroneous_probability)
        restored.append(recovered)
    with reader._inference():
        query = torch.tensor([recency.QUERY] * len(PATTERNS), device=reader.centers.device)

        def through_qwen(values):
            return reader.read_qwen(query, torch.tensor(values, device=query.device))

        before, incorrect, after = (through_qwen(probabilities) for probabilities in (initial, wrong, restored))
        assert torch.equal(before, after)
        return before.tolist(), {"patterns": len(PATTERNS), "restored": len(PATTERNS),
                                 "changedByIncorrectEvidence": int((before != incorrect).sum()),
                                 "maxRestorationDelta": float((after - before).abs().max())}


def run(checkpoint, weights, device):
    torch.set_num_threads(4)
    weights.mkdir(parents=True, exist_ok=True)
    populations = {name: tuple(trial.population(reset, "control")) for name, reset in trial.REGIMES.items()}
    probabilities, frequency = training_data(populations)
    readers, logs = {}, {}
    for name, architecture in (("individual", recency.IndependentWriter), ("relational", RelationMemory)):
        memory, logs[name] = recency.fit(weights, name, architecture, probabilities, frequency,
                                        device=device, patterns=PATTERNS, descriptors=DESCRIPTORS)
        readers[name] = recency.read(memory, patterns=PATTERNS, descriptors=DESCRIPTORS)
    assert logs["relational"]["parameters"] == logs["individual"]["parameters"]
    reader = PersistentRTM.load(checkpoint, weights / "relational.safetensors", scope="route-control", warmup=False)
    qwen, correction = read_after_correction(reader)
    readers["qwen"] = dict(zip(PATTERNS, qwen, strict=True))
    readers["exact"] = probabilities

    losses, agreement = {}, {}
    for method, table in readers.items():
        # The network can assign different values to permutations, so score all 64 patterns with their mass.
        by_key = defaultdict(list)
        for pattern in PATTERNS:
            by_key[reduced(pattern)].append(table[pattern])
        losses[method] = {
            name: sum(trial.expected_brier(((observed, hit, mass / len(by_key[observed])),),
                                           {observed: value}, (0, 1, 2, 3))
                      for observed, hit, mass in rows for value in by_key[observed])
            for name, rows in populations.items()
        }
        agreement[method] = sum((table[pattern] > recency.POWER) == (probabilities[pattern] > recency.POWER)
                                for pattern in PATTERNS)
    return {"run": 542, "developmentOnly": True, "exactPatterns": len(PATTERNS), "training": logs,
            "expectedBrier": losses, "actionAgreementWithExact": agreement, "correction": correction}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.device), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
