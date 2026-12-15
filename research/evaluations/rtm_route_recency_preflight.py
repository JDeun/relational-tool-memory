"""Check whether independent evidence from different periods improves route choice."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from rtm_model.memory import Observation, RelationMemory
from rtm_model.qwen import PersistentRTM
from rtm_persistent_capacity import IndependentWriter
from rtm_signed_route_transfer import native
from rtm_source_reading_plan import confidence_interval

NAMESPACE = "rtm/539/independent-recency-development"
HIT = (Fraction(1, 8), Fraction(15, 16))
FALSE_PROOF = (Fraction(1, 2), Fraction(1, 8))
SENSITIVITY = Fraction(7, 8)
SHIFT = Fraction(3, 4)
POWER = Fraction(2, 3)
SEED = 53901
STEPS = 800
CAPABILITY = (1, 0, 0, 0)
DESCRIPTORS = tuple((*CAPABILITY, *coordinates, 1) for coordinates in ((1, 0), (1, 0), (0, 0), (0, 0), (1, 1)))
QUERY = (*CAPABILITY, 0, 1, 1)
PATTERNS = tuple((bits[:4], bits[4]) for bits in product((0, 1), repeat=5))
SAMPLES = 1024


def bit_mass(bit, probability):
    return probability if bit else 1 - probability


def population(last_shift):
    for old, recent, current in product((0, 1), repeat=3):
        latent = Fraction(1, 2) * bit_mass(old != recent, SHIFT) * bit_mass(recent != current, last_shift)
        if latent == 0:
            continue
        for history, proof in PATTERNS:
            history_mass = latent
            for i, hit in enumerate(history):
                history_mass *= bit_mass(hit, HIT[old if i < 2 else recent])
            for hit in (0, 1):
                proof_rate = SENSITIVITY if hit else FALSE_PROOF[current]
                yield history, proof, hit, history_mass * bit_mass(hit, HIT[current]) * bit_mass(proof, proof_rate)


def present(_history, proof):
    return proof


def count(history, proof):
    return sum(history), proof


def chronological(history, proof):
    return sum(history[:2]), sum(history[2:]), proof


def exact(rows, key):
    mass, hits = defaultdict(Fraction), defaultdict(Fraction)
    for history, proof, hit, weight in rows:
        value = key(history, proof)
        mass[value] += weight
        hits[value] += hit * weight
    return {(history, proof): hits[key(history, proof)] / mass[key(history, proof)] for history, proof in PATTERNS}


def route_probability(hit):
    return Fraction(1, 2) + Fraction(3, 8) * hit


def risk(rows, predictor):
    result = Fraction()
    for history, proof, hit, weight in rows:
        estimate = predictor[history, proof]
        take_lane = estimate > POWER
        actual = route_probability(hit) if take_lane else Fraction(3, 4)
        confidence = route_probability(estimate) if take_lane else Fraction(3, 4)
        result += weight * (actual * (1 - actual) + (confidence - actual) ** 2) * Fraction(3, 4)
    return float(result)


def weights(truth):
    probabilities = exact(truth, lambda h, w: (h, w))
    frequencies = defaultdict(Fraction)
    for history, proof, _hit, mass in truth:
        frequencies[history, proof] += mass
    return probabilities, frequencies


def fit(folder, arm, architecture, probability, frequency, *, device, patterns=PATTERNS, descriptors=DESCRIPTORS):
    torch.manual_seed(SEED)
    model = architecture().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    n = len(patterns)
    x = torch.tensor([descriptors] * n, device=device, dtype=torch.float32)
    y = torch.tensor([(*history, proof) for history, proof in patterns], device=device, dtype=torch.float32)
    q = torch.tensor([[QUERY]] * n, device=device, dtype=torch.float32)
    groups = torch.arange(len(descriptors), device=device).expand(n, -1)
    mass = torch.ones_like(y)
    targets = torch.tensor([float(probability[key]) for key in patterns], device=device)
    importance = torch.tensor([float(frequency[key]) for key in patterns], device=device)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        score = model(x, y, mass, groups, q)[:, 0]
        loss = (F.binary_cross_entropy_with_logits(score, targets, reduction="none") * importance).sum()
        loss.backward()
        optimizer.step()
    model = model.cpu().eval().requires_grad_(False)
    save_file(model.state_dict(), folder / f"{arm}.safetensors")
    return model, {"steps": STEPS, "parameters": sum(p.numel() for p in model.parameters()), "loss": float(loss.detach())}


def read(model, *, patterns=PATTERNS, descriptors=DESCRIPTORS):
    result = {}
    for history, proof in patterns:
        records = [Observation(f"evidence-{i}", str(i), d, y, "intervention")
                   for i, (d, y) in enumerate(zip(descriptors, (*history, proof), strict=True))]
        model.restore(records, 1)
        output, = model.predict([QUERY])
        assert output is not None
        result[history, proof] = output
    return result


def development(predictors, last_shift, namespace, label):
    rng = Random(f"{namespace}/{label}")
    rows = []
    for site in range(SAMPLES):
        old = rng.randrange(2)
        recent = old ^ int(rng.random() < float(SHIFT))
        current = recent ^ int(rng.random() < float(last_shift))
        family = site % 4
        history = tuple(native(family, rng.random() < float(HIT[mode]), site) for mode in (old, old, recent, recent))
        hit = native(family, rng.random() < float(HIT[current]), site)
        proof = native(family, rng.random() < float(SENSITIVITY if hit else FALSE_PROOF[current]), site)
        changed = native(family, bool(rng.randrange(2)), site)
        noise = rng.random()
        row = {}
        for name, predictor in predictors.items():
            estimate = float(predictor[history, proof])
            chosen = estimate > float(POWER)
            actual_quality = float(route_probability(hit)) if chosen else .75
            observed = native(family, bool(changed) ^ (noise >= actual_quality), site)
            confidence = float(route_probability(estimate)) if chosen else .75
            forecast = confidence if observed else 1 - confidence
            row[name] = Fraction(3, 4) * (forecast - changed) ** 2
        rows.append(row)
    comparison = [row["count"] - row["qwen"] for row in rows]
    chronological_comparison = [row["chronological"] - row["qwen"] for row in rows]
    no_history_comparison = [row["noHistory"] - row["qwen"] for row in rows]
    return {"sites": len(rows), "brier": {name: mean(row[name] for row in rows) for name in predictors},
            "qwenGainOverCount": mean(comparison), "pairedInterval": confidence_interval(comparison),
            "qwenGainOverChronological": {"mean": mean(chronological_comparison),
                                          "pairedInterval": confidence_interval(chronological_comparison)},
            "qwenGainOverNoHistory": {"mean": mean(no_history_comparison),
                                      "pairedInterval": confidence_interval(no_history_comparison)}}


def run(checkpoint, folder, device, *, robust=False):
    torch.set_num_threads(4)
    folder.mkdir(parents=True, exist_ok=True)
    constant, silent = tuple(population(Fraction(0))), tuple(population(Fraction(1, 2)))
    assert sum(r[-1] for r in constant) == sum(r[-1] for r in silent) == 1
    if robust:
        fraction = Fraction(3, 4)
        training_population = tuple((*row[:-1], row[-1] * fraction) for row in constant)
        training_population += tuple((*row[:-1], row[-1] * (1 - fraction)) for row in silent)
    else:
        training_population = constant
    predictors = {name: exact(training_population, key) for name, key in (
        ("noHistory", present), ("count", count), ("chronological", chronological))}
    ground, frequency = weights(training_population)
    log = {}
    for name, architecture in (("relational", RelationMemory), ("individual", IndependentWriter)):
        model, log[name] = fit(folder, name, architecture, ground, frequency, device=device)
        predictors[name] = read(model)
    assert log["relational"]["parameters"] == log["individual"]["parameters"]
    reader = PersistentRTM.load(checkpoint, folder / "relational.safetensors", scope="route-recency", warmup=False)
    with reader._inference():
        query = torch.tensor([QUERY] * len(PATTERNS), device=reader.centers.device)
        values = torch.tensor([predictors["relational"][key] for key in PATTERNS], device=query.device)
        predictors["qwen"] = dict(zip(PATTERNS, reader.read_qwen(query, values).tolist(), strict=True))
    namespace, run_number = ("rtm/540/mixed-regime-development", 540) if robust else (NAMESPACE, 539)
    result = {"run": run_number, "developmentOnly": True, "training": log,
              "expectedBrier": {"steadyRecent": {k: risk(constant, table) for k, table in predictors.items()},
                                "silentChange": {k: risk(silent, table) for k, table in predictors.items()}},
              "nativeDevelopment": {"steadyRecent": development(predictors, Fraction(0), namespace, "steady-recent"),
                                    "silentChange": development(predictors, Fraction(1, 2), namespace, "silent-change")}}
    if robust:
        result["trainingMixture"] = {"steadyRecent": float(fraction), "silentChange": float(1 - fraction)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--robust", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.device, robust=args.robust), indent=2, sort_keys=True))
