"""Transfer partially observed sources with learned and marginal rule memories."""

import argparse
import json
from collections import Counter
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import torch
from rtm_discovered_learned_memory import PROFILES, measures, policy_source
from rtm_function_worlds import QUERIES, descriptor
from rtm_joint_policy_transfer import ANCHOR_QUERIES, JointEvents, JointPairs, fit_joint
from rtm_sparse_policy_transfer import (
    CELLS,
    DEVELOPMENT,
    HELD_PER_GROUP,
    TARGETS,
    RuleControls,
    actual,
    decode,
    effects,
    restore_training,
    train,
    world,
)
from rtm_train_discovered_memory import SUPPORT
from rtm_unlogged_conditions import brier

from rtm_model.memory import Observation
from rtm_model.qwen import PersistentRTM

ARCHITECTURES = (JointPairs, JointEvents)
FROZEN_COMMIT = "8e81e5cc5e5093598bccc359442b6c30bddbf9bb"
DIRECT = ("local_rule", "empirical_rule", "factored_history", "factored_uniform")
TABLES = tuple(product((0, 1), repeat=4))


def partial_world(split, index, *, shifted=False):
    policies, recorded = world(f"partial-474-{split}", index, shifted=shifted)
    rng = Random(f"rtm/474/source-mask/{split}/{index}")
    left = rng.choice((1, 2))
    extension = rng.randrange(3)
    extra_source = rng.randrange(2)
    for kind, axis in enumerate((left, 3 - left)):
        granted = {0, axis}
        if extension == 2 or (extension == 1 and kind == extra_source):
            granted.add(rng.choice((3 - axis, 3)))
        recorded.difference_update((kind, cell, 1) for cell in CELLS if cell not in granted)
    return policies, recorded


def compatible(observations):
    return tuple(mask for mask in TABLES if all(mask[cell] == label for cell, label in observations.items()))


def weighted_outcomes(mass, available, held):
    total = sum(mass[table] for table in available)
    assert total > 0
    return tuple(sum(mass[table] * table[cell] for table in available) / total for cell in held)


def simulator_matches(left, right, kind, anchor, target):
    matches = [index for index, policy in enumerate((left, right)) if policy[0] == anchor]
    source = matches[0] if len(matches) == 1 else kind - 2
    origin = (effects(left), effects(right))
    expected = (*origin[source][:2], origin[1 - source][2])
    return sum(a == b for a, b in zip(expected, effects(target), strict=True))


class SparseRules:
    def __init__(self, development):
        self.rules = RuleControls(development)
        self.source_counts = [Counter(policy[kind] for policy, _ in development) for kind in (0, 1)]

    def forecasts(self, kind, sources, observed, held, *, shifted):
        compatible_sources = [compatible(records) for records in sources]
        assert all(values for values in compatible_sources)
        available = compatible(observed)
        anchor = observed[0]
        empirical, factored_history, factored_uniform, oracle = (Counter() for _ in range(4))
        strength = .75 if shifted else .915
        for left, right in product(*compatible_sources):
            frequency = self.rules.whole.get((kind, left, right, anchor), {})
            targets, _, weights = self.rules.policy_weights(kind, (left, right), {0: anchor})
            history = (1 + self.source_counts[0][left]) * (1 + self.source_counts[1][right])
            for target, weight in zip(targets, weights, strict=True):
                empirical[target] += frequency.get(target, 0) + .5
                factored_history[target] += history * weight
                factored_uniform[target] += weight
                matches = simulator_matches(left, right, kind, anchor, target)
                oracle[target] += strength ** matches * (1 - strength) ** (3 - matches)
        return {
            "local_rule": tuple(mean(mask[cell] for mask in available) for cell in held),
            "empirical_rule": weighted_outcomes(empirical, available, held),
            "factored_history": weighted_outcomes(factored_history, available, held),
            "factored_uniform": weighted_outcomes(factored_uniform, available, held),
            "oracle_family": weighted_outcomes(oracle, available, held),
        }


@torch.inference_mode()
def check_absent_source_labels(memory, development):
    policies, recorded = development[0]
    labels = torch.tensor([[policies[kind][cell] * malformed for kind, cell, malformed in SUPPORT]], dtype=torch.float32)
    present = torch.tensor([[row in recorded for row in SUPPORT]])
    source = torch.tensor([[kind < 2 for kind, _, _ in SUPPORT]])
    flipped = torch.where(source & ~present, 1 - labels, labels)
    assert not torch.equal(labels, flipped)
    inputs = torch.tensor([QUERIES], dtype=torch.float32)
    queries = torch.tensor([ANCHOR_QUERIES], dtype=torch.float32)
    groups = torch.arange(len(SUPPORT)).unsqueeze(0)
    initial = memory(inputs, labels, present.float(), groups, queries)
    assert torch.equal(initial, memory(inputs, flipped, present.float(), groups, queries))


def capture(db, arms, rules, index, *, shifted, split):
    group = "shifted" if shifted else "stable"
    policies, support = partial_world(f"{split}-{group}", index, shifted=shifted)
    marked = f"{group}-{index}"
    items, observed = [], {}
    for kind, cell, malformed in sorted(support):
        key = f"{marked}-known-{kind}-{cell}-{malformed}"
        result = actual(db, policies, kind, cell, malformed, key)
        observed[kind, cell, malformed] = result
        items.append(Observation(key, key, descriptor(kind, *measures(db, PROFILES[cell]), malformed), result,
                                 "intervention" if cell else "observation"))
    source = [{cell: observed[kind, cell, 1] for cell in CELLS if (kind, cell, 1) in observed} for kind in (0, 1)]
    assert all(2 <= len(values) <= 3 for values in source)
    estimates = {}
    held = []
    targets = {}
    for kind in TARGETS:
        local = {cell: observed[kind, cell, 1] for cell in CELLS if (kind, cell, 1) in observed}
        targets[str(kind)] = sorted(local.items())
        missing = [cell for cell in CELLS if cell not in local]
        held.extend((kind, cell) for cell in missing)
        for name, values in rules.forecasts(kind, source, local, missing, shifted=shifted).items():
            estimates.setdefault(name, []).extend(values)
    descriptors = [descriptor(kind, *measures(db, PROFILES[cell]), 1) for kind, cell in held]
    for name, memory in arms.items():
        memory.replace_observations(items)
        estimates[name + "_raw"] = memory.predict(descriptors)
        assert all(value is not None for value in estimates[name + "_raw"])

    witness = next(item for item in items if item.kind == "intervention")
    kind = witness.descriptor[:4].index(1)
    a, b = witness.descriptor[4:6]
    memory = arms["pairs"]
    saved = memory._state_relations.clone()
    memory.correct(replace(witness, rejected=1 - witness.rejected))
    changed = memory.predict(descriptors) != estimates["pairs_raw"]
    assert not torch.equal(memory._state_relations, saved)
    recovered = actual(db, policies, kind, a + 2 * b, 1, f"{marked}-independent-recheck")
    assert recovered == witness.rejected
    memory.correct(replace(witness, rejected=recovered))
    assert torch.equal(memory._state_relations, saved) and memory.predict(descriptors) == estimates["pairs_raw"]
    return {"world": index, "group": group, "observedSources": [sorted(records.items()) for records in source], "targetEvidence": targets,
            "inputs": held, "support": len(items), "probabilities": estimates, "forecastChangedOnCorrection": changed}, descriptors, policies


def collect(arms, rules, *, split, model):
    with closing(policy_source()) as db:
        prepared = [capture(db, arms, rules, index, shifted=shifted, split=split)
                    for shifted, index in product((False, True), range(HELD_PER_GROUP))]
        if model is not None:
            decode(model, prepared, arms)
        rows = [row for row, _, _ in prepared]
        commitment = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        for row, _, policies in prepared:
            row["labels"] = [actual(db, policies, kind, cell, 1, f"{row['group']}-{row['world']}-held-{kind}-{cell}")
                             for kind, cell in row["inputs"]]
            row["scores"] = {name: brier(values, row["labels"])["brier"] for name, values in row["probabilities"].items()}
    return rows, commitment


def summarize(rows, *, raw, frozen_threshold):
    cohorts = {"all": rows}
    cohorts.update({group: [row for row in rows if row["group"] == group] for group in ("stable", "shifted")})
    scores = {key: {name: mean(row["scores"][name] for row in values) for name in values[0]["scores"]}
              for key, values in cohorts.items()}
    for kind in TARGETS:
        scores[str(kind)] = {
            name: mean(mean((p - y) ** 2 for (tool, _), p, y in zip(row["inputs"], row["probabilities"][name], row["labels"], strict=True)
                            if tool == kind) for row in rows) for name in rows[0]["scores"]}
    pairs, events, frozen = (f"{arm}_raw" if raw else arm for arm in ("pairs", "events", "frozen"))
    total = scores["all"]
    direct_gain = min(total[name] for name in DIRECT) - total[pairs]
    neural_gain = total[events] - total[pairs]
    previous_gain = total[frozen] - total[pairs]
    regression = max(scores[group][pairs] - min(scores[group][name] for name in (*DIRECT, events))
                     for group in ("stable", "shifted", *(str(kind) for kind in TARGETS)))
    changed = sum(row["forecastChangedOnCorrection"] for row in rows)
    gates = {"neuralGain": neural_gain >= .01, "ruleGain": direct_gain >= .01,
             "boundedGroupRegression": regression <= .015, "correctionChangesForecast": changed > 0}
    return {"scores": scores, "neuralGain": neural_gain, "ruleGain": direct_gain, "frozenGain": previous_gain,
            "frozenGainReached": previous_gain >= frozen_threshold, "worstGroupRegression": regression,
            "correctionChangedWorlds": changed, "gates": gates, "accepted": all(gates.values())}


def run(args, *, run_id=474, architecture=ARCHITECTURES, frozen_commit=FROZEN_COMMIT, frozen_threshold=.02, split="physical"):
    torch.set_num_threads(4)
    development = [partial_world("development", index) for index in range(DEVELOPMENT)]
    if args.use_trained:
        arms, metadata = restore_training(args.out, args.release_commit, architecture)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        arms, metadata = train(torch.device(args.device), development, args.out, args.release_commit, architecture, fit_joint)
    for memory in arms.values():
        check_absent_source_labels(memory, development)
    if args.train_only:
        return metadata
    frozen, details = restore_training(args.frozen, frozen_commit, ARCHITECTURES)
    arms["frozen"] = frozen["pairs"]
    model = None if args.raw_only else PersistentRTM.load(args.checkpoint, args.weights, scope=f"partial-source-{run_id}", warmup=False)
    rows, commitment = collect(arms, SparseRules(development), split=split, model=model)
    return {"run": run_id, **metadata, "frozenWeightSha256": details["weightSha256"]["pairs"], "rawOnly": args.raw_only,
            "heldWorlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "actualSupportExecutions": sum(row["support"] for row in rows), "forecastCommitment": commitment,
            "absentLabelsInvariant": True, "exactReplay": True, "rows": rows,
            **summarize(rows, raw=args.raw_only, frozen_threshold=frozen_threshold)}


def arguments():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument("--use-trained", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--raw-only", action="store_true")
    args = parser.parse_args()
    if args.use_trained and (args.frozen is None or (not args.raw_only and (args.checkpoint is None or args.weights is None))):
        parser.error("Evaluation requires frozen R468 weights and the Qwen reader unless raw-only is selected.")
    return args


if __name__ == "__main__":
    print(json.dumps(run(arguments()), indent=2, sort_keys=True))
