"""Refit source acquisition and conditional readout with mixed policy changes."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from random import Random

import torch
from rtm_directional_transport_holdout import stdio
from rtm_joint_policy_transfer import fit_joint
from rtm_learned_source_acquisition import (
    CONTROLS,
    TRAINING_COMMIT,
    HistoricalPolicies,
    shift_targets,
    summarize,
    transport_label,
    trial,
)
from rtm_partial_source_transfer import (
    ARCHITECTURES,
    check_absent_source_labels,
    partial_world,
)
from rtm_source_reading_plan import HELD_PER_GROUP, source_candidates
from rtm_sparse_policy_transfer import DEVELOPMENT, restore_training, train


def world_with_change(split, number, *, shifted, flip_rate):
    group = "shifted" if shifted else "stable"
    policies, support = partial_world(f"transport-479-{split}-{group}", number, shifted=shifted)
    rng = Random(f"rtm/479/{split}/common-effect/{number}")
    if shifted and rng.random() < flip_rate:
        policies = shift_targets(policies, rng.randrange(3))
    return policies, support


def development_world(number):
    shifted = number >= DEVELOPMENT // 2
    policies, support = world_with_change("development", number, shifted=shifted, flip_rate=.4)
    if number % 2:
        observed = [{cell for kind, cell, malformed in support if kind == tool and malformed} for tool in (0, 1)]
        candidates = source_candidates(observed)
        point = Random(f"rtm/479/development/extra/{number}").choice(candidates)
        support.add((*divmod(point, 4), 1))
    return policies, support


def held_world(number):
    return world_with_change("held", number, shifted=number >= HELD_PER_GROUP, flip_rate=.55)


def run(args):
    torch.set_num_threads(1)
    development = [development_world(number) for number in range(DEVELOPMENT)]
    if args.train_only:
        args.weights.mkdir(parents=True, exist_ok=True)
        models, metadata = train(torch.device(args.device), development, args.weights, args.release_commit, ARCHITECTURES,
                                 fit_joint)
        for memory in models.values():
            check_absent_source_labels(memory, development)
        return metadata
    models, metadata = restore_training(args.weights, args.release_commit, ARCHITECTURES)
    old, archived = restore_training(args.frozen, TRAINING_COMMIT, ARCHITECTURES)
    models["frozen"] = old["pairs"]
    result = trial(models, HistoricalPolicies(development), held_world, __file__, 479)
    scores, intervals, gates = summarize(result["rows"], (*CONTROLS, "frozen"))
    gates["improvedFrozenReadout"] = scores["all"]["frozen_matched"] - scores["all"]["pairs_native"] >= .01
    return {**result, "training": metadata, "frozenWeightSha256": archived["weightSha256"]["pairs"],
            "scores": scores, "pairedIntervals": intervals, "gates": gates, "accepted": all(gates.values())}


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio"]:
        stdio(partial(transport_label, scenario=held_world), name="Adaptation to shared policy shifts")
    else:
        parser = argparse.ArgumentParser()
        stage = parser.add_mutually_exclusive_group(required=True)
        stage.add_argument("--train-only", action="store_true")
        stage.add_argument("--use-trained", action="store_true")
        parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--frozen", type=Path)
        parser.add_argument("--release-commit", required=True)
        args = parser.parse_args()
        if args.use_trained and args.frozen is None:
            parser.error("Evaluation requires archived R474 weights through --frozen.")
        print(json.dumps(run(args), separators=(",", ":"), sort_keys=True))
