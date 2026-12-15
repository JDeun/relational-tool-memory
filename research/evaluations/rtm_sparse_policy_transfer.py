"""Prospective native-tool transfer with equally trained memory and rule controls."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_directional_relation_write import DirectionalMemory
from rtm_discovered_learned_memory import PROFILES, measures, policy_source
from rtm_function_worlds import descriptor
from rtm_gated_discovered_memory import native_variant
from rtm_train_discovered_memory import BATCH, STEPS, SUPPORT, fit
from rtm_unlogged_conditions import brier
from safetensors.torch import load_file, save_file

from rtm_model.memory import SLOTS, WIDTH, Observation, RelationMemory
from rtm_model.qwen import PersistentRTM

DEVELOPMENT = 1536
HELD_PER_GROUP = 48
TARGETS = (2, 3)
CELLS = range(4)
TRAINED = ("pairs", "events")
RULES = ("local_rule", "empirical_rule", "factored_rule")


def table(anchor, effects):
    a, b, joint = effects
    return anchor, anchor ^ a, anchor ^ b, anchor ^ a ^ b ^ joint


def effects(values):
    first, a, b, last = values
    return first ^ a, first ^ b, first ^ a ^ b ^ last


def world(split, index, *, shifted=False):
    rng = Random(f"rtm/467/{split}/{index}")
    anchors = [rng.randrange(2) for _ in range(4)]
    sources = [tuple(rng.randrange(2) for _ in range(3)) for _ in range(2)]
    policies = [table(anchor, source) for anchor, source in zip(anchors[:2], sources, strict=True)]
    support = {(kind, cell, 1) for kind in (0, 1) for cell in CELLS}
    support.update((kind, 0, 0) for kind in range(4))
    for kind in TARGETS:
        same = [i for i in (0, 1) if anchors[i] == anchors[kind]]
        primary = same[0] if len(same) == 1 else kind - 2
        plan = (sources[primary][0], sources[primary][1], sources[1 - primary][2])
        rate = .50 if shifted else .83
        policies.append(table(anchors[kind], tuple(value if rng.random() < rate else rng.randrange(2) for value in plan)))
        support.add((kind, 0, 1))
        if (index + kind) % 2:
            support.add((kind, 1 + rng.randrange(2), 1))
    return tuple(policies), support


class EventMemory(DirectionalMemory):
    """Use the same writer and readout on individual records with no pair features."""

    def __init__(self, *, relational):
        super().__init__(relational=False)

    def write_state(self, descriptors, outcomes, mass, groups):
        state = RelationMemory.write_state(self, descriptors, outcomes, mass, groups)
        signed = outcomes.unsqueeze(-1) * 2 - 1
        rows = torch.cat((descriptors, 2 * descriptors - 1, outcomes.unsqueeze(-1),
                          1 - outcomes.unsqueeze(-1), descriptors * signed), dim=-1)
        addresses, content = self.write(rows).split((SLOTS, WIDTH), dim=-1)
        amount = self.address_weights(addresses, descriptors) * mass.unsqueeze(-1)
        pooled = amount.transpose(1, 2) @ content / (amount.sum(dim=1).unsqueeze(-1) + .05)
        return state._replace(relations=pooled)


ARCHITECTURES = (DirectionalMemory, EventMemory)


class RuleControls:
    def __init__(self, training):
        self.whole = defaultdict(Counter)
        self.backoff = defaultdict(Counter)
        self.axes = defaultdict(Counter)
        for policies, _ in training:
            for kind in TARGETS:
                left, right = policies[:2]
                target = policies[kind]
                anchor = target[0]
                self.whole[kind, left, right, anchor][target] += 1
                self.backoff[kind, anchor][target] += 1
                for axis, (first, second, value) in enumerate(zip(effects(left), effects(right), effects(target), strict=True)):
                    self.axes[kind, axis, left[0], right[0], anchor, first, second][value] += 1

    def policy_weights(self, kind, sources, observed):
        left, right = sources
        anchor = observed[0]
        candidates = [mask for mask in product(range(2), repeat=4)
                      if all(mask[point] == value for point, value in observed.items())]
        joint = self.whole.get((kind, left, right, anchor), {})
        base = self.backoff[kind, anchor]
        total = sum(base.values())
        estimates = []
        for axis, (first, second) in enumerate(zip(effects(left), effects(right), strict=True)):
            seen = self.axes.get((kind, axis, left[0], right[0], anchor, first, second), {})
            estimates.append((seen.get(1, 0) + 1) / (sum(seen.values()) + 2))
        empirical = [joint.get(mask, 0) + 8 * (base[mask] + 1) / (total + 8) for mask in candidates]
        factored = []
        for mask in candidates:
            weight = 1.
            for chance, value in zip(estimates, effects(mask), strict=True):
                weight *= chance if value else 1 - chance
            factored.append(weight)
        return candidates, empirical, factored

    def forecast(self, kind, sources, observed, cell):
        candidates, empirical, factored = self.policy_weights(kind, sources, observed)
        outcomes = [mask[cell] for mask in candidates]

        def weighted(weights):
            return sum(weight * label for weight, label in zip(weights, outcomes, strict=True)) / sum(weights)

        return mean(outcomes), weighted(empirical), weighted(factored)


def actual(db, policies, kind, cell, malformed, marker):
    profile = PROFILES[cell]
    a, b = measures(db, profile)
    assert a + 2 * b == cell
    strict = policies[kind][a + 2 * b]
    return int(native_variant(db, kind, profile, malformed, (strict,) * 4, ((0, 0),) * 4, marker))


def sha256_file(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def train(device, training, output, commit, architectures, fit_model):
    labels = torch.tensor([[policies[kind][cell] * malformed for kind, cell, malformed in SUPPORT]
                           for policies, _ in training], dtype=torch.float32, device=device)
    observed = torch.tensor([[request in support for request in SUPPORT] for _, support in training], device=device)
    arms, logs = {}, {}
    for name, architecture in zip(TRAINED, architectures, strict=True):
        arms[name], logs[name] = fit_model(device, relational=True, labels=labels, support=observed, architecture=architecture)
        save_file(arms[name].state_dict(), output / f"{name}.safetensors")
    counts = {name: sum(p.numel() for p in model.parameters()) for name, model in arms.items()}
    assert len(set(counts.values())) == 1
    metadata = {"releaseCommit": commit, "trainingDevice": str(device), "updates": STEPS, "batchSize": BATCH,
                "developmentWorlds": DEVELOPMENT, "trainingLoss": logs, "parameters": counts,
                "weightSha256": {name: sha256_file(output / f"{name}.safetensors") for name in TRAINED}}
    (output / "training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return arms, metadata


def restore_training(output, commit, architectures):
    metadata = json.loads((output / "training.json").read_text())
    assert metadata["releaseCommit"] == commit
    arms = {}
    for name, architecture in zip(TRAINED, architectures, strict=True):
        path = output / f"{name}.safetensors"
        assert sha256_file(path) == metadata["weightSha256"][name]
        arms[name] = architecture(relational=True).eval().requires_grad_(False)
        arms[name].load_state_dict(load_file(path), strict=True)
    return arms, metadata


def prepare(db, arms, rules, index, *, shifted, split="physical"):
    group = "shifted" if shifted else "stable"
    policies, support = world(f"{split}-{group}", index, shifted=shifted)
    marked = f"{group}-{index}"
    items, observed = [], {}
    for kind, cell, malformed in sorted(support):
        key = f"{marked}-known-{kind}-{cell}-{malformed}"
        observed[kind, cell, malformed] = result = actual(db, policies, kind, cell, malformed, key)
        items.append(Observation(key, key, descriptor(kind, *measures(db, PROFILES[cell]), malformed), result,
                                 "intervention" if cell else "observation"))
    held = [(kind, cell) for kind in TARGETS for cell in CELLS if (kind, cell, 1) not in support]
    descriptors = [descriptor(kind, *measures(db, PROFILES[cell]), 1) for kind, cell in held]
    sources = [tuple(observed[kind, cell, 1] for cell in CELLS) for kind in (0, 1)]
    controls = [rules.forecast(kind, sources, {i: observed[kind, i, 1] for i in CELLS if (kind, i, 1) in support}, cell)
                for kind, cell in held]
    probabilities = {name: list(values) for name, values in zip(RULES, zip(*controls, strict=True), strict=True)}
    for name, memory in arms.items():
        memory.replace_observations(items)
        forecast = memory.predict(descriptors)
        assert all(value is not None for value in forecast)
        probabilities[name + "_raw"] = forecast

    checked = next(item for item in items if item.kind == "intervention")
    kind = checked.descriptor[:4].index(1)
    a, b = checked.descriptor[4:6]
    memory = arms["pairs"]
    saved = memory._state_relations.clone()
    memory.correct(replace(checked, rejected=1 - checked.rejected))
    changed = memory.predict(descriptors) != probabilities["pairs_raw"]
    assert not torch.equal(memory._state_relations, saved)
    recovered = actual(db, policies, kind, a + 2 * b, 1, f"{marked}-independent-recheck")
    assert recovered == checked.rejected
    memory.correct(replace(checked, rejected=recovered))
    assert torch.equal(memory._state_relations, saved) and memory.predict(descriptors) == probabilities["pairs_raw"]
    memory.replace_observations(reversed(items))
    assert torch.equal(memory._state_relations, saved) and memory.predict(descriptors) == probabilities["pairs_raw"]
    return {"world": index, "group": group, "inputs": held, "support": len(items), "probabilities": probabilities,
            "forecastChangedOnCorrection": changed}, descriptors, policies


@torch.inference_mode()
def decode(model, prepared, arms):
    descriptors = torch.tensor([query for _, queries, _ in prepared for query in queries], dtype=torch.float32)
    for name in arms:
        raw = torch.tensor([value for row, _, _ in prepared for value in row["probabilities"][name + "_raw"]])
        answers = [value for query, probabilities in zip(descriptors.split(24), raw.split(24), strict=True)
                   for value in model.read_qwen(query, probabilities).tolist()]
        offset = 0
        for row, _, _ in prepared:
            size = len(row["inputs"])
            row["probabilities"][name] = answers[offset:offset + size]
            offset += size
        assert offset == len(answers)


def evaluate(model, arms, rules, split):
    with closing(policy_source()) as db:
        prepared = [prepare(db, arms, rules, index, shifted=shifted, split=split)
                    for shifted, index in product((False, True), range(HELD_PER_GROUP))]
        decode(model, prepared, arms)
        scores = [row for row, _, _ in prepared]
        commitment = sha256(json.dumps(scores, sort_keys=True).encode()).hexdigest()
        for row, _, policies in prepared:
            labels = [actual(db, policies, kind, cell, 1, f"{row['group']}-{row['world']}-held-{kind}-{cell}")
                      for kind, cell in row["inputs"]]
            row["labels"] = labels
            row["scores"] = {name: brier(values, labels)["brier"] for name, values in row["probabilities"].items()}
    return scores, commitment


def report_scores(rows):
    names = rows[0]["scores"]
    scores = {group: {name: mean(row["scores"][name] for row in rows if group == "all" or row["group"] == group)
                      for name in names} for group in ("all", "stable", "shifted")}
    scores_by_tool = {}
    for kind in TARGETS:
        scores_by_tool[kind] = {name: mean(mean((probability - label) ** 2 for (tool, _), label, probability in
                                               zip(row["inputs"], row["labels"], row["probabilities"][name], strict=True)
                                               if tool == kind) for row in rows) for name in names}
    all_scores = scores["all"]
    rule_gain = min(all_scores[name] for name in RULES) - all_scores["pairs"]
    neural_gain = all_scores["events"] - all_scores["pairs"]
    regression = max(scores[group]["pairs"] - min(scores[group][name] for name in (*RULES, "events"))
                     for group in ("stable", "shifted"))
    changed = sum(row["forecastChangedOnCorrection"] for row in rows)
    gates = {"neuralGain": neural_gain >= .01, "ruleGain": rule_gain >= .01,
             "boundedGroupRegression": regression <= .015, "correctionChangesForecast": changed > 0}
    return {"scores": scores, "byTool": scores_by_tool, "neuralGain": neural_gain, "ruleGain": rule_gain,
            "worstGroupRegression": regression, "correctionChangedWorlds": changed, "gates": gates,
            "accepted": all(gates.values())}


def run(args, *, run_id=467, architectures=ARCHITECTURES, fit_model=fit, split="physical"):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    development = [world("development", index) for index in range(DEVELOPMENT)]
    if args.use_trained:
        arms, metadata = restore_training(args.out, args.release_commit, architectures)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        arms, metadata = train(device, development, args.out, args.release_commit, architectures, fit_model)
    if args.train_only:
        return metadata
    if args.checkpoint is None or args.weights is None or args.previous is None:
        raise ValueError("Evaluating requires the checkpoint and both reference weight files.")
    earlier = DirectionalMemory(relational=True).eval().requires_grad_(False)
    earlier.load_state_dict(load_file(args.previous), strict=True)
    arms["previous"] = earlier
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="sparse-transfer-467", warmup=False)
    rows, digest = evaluate(reader, arms, RuleControls(development), split)
    return {"run": run_id, **metadata, "heldWorlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "actualSupportExecutions": sum(row["support"] for row in rows), "forecastCommitment": digest,
            "exactReplay": True, "rows": rows, **report_scores(rows)}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--use-trained", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(arguments()), indent=2, sort_keys=True))
