import argparse
from hashlib import file_digest
import json
from pathlib import Path
import signal
from time import monotonic

from safetensors.torch import load_file, save_file
import torch

from rtm_model.memory import RelationMemory
from rtm_function_worlds import World
from rtm_persistent_transfer import SEED, evaluate, fit, training


def sparse_support(observations):
    shape = (0, 0, 1)
    baseline = [row for row in observations if row.descriptor[4:] == shape]
    interventions = [next(row for row in observations if row.descriptor[4:] == context)
                     for context in ((1, 0, 1), (0, 1, 1))]
    return baseline + interventions


def training_examples(worlds):
    dense = training(worlds)
    full = torch.ones_like(dense[1])
    sparse = []
    for world in worlds:
        chosen = {record.identity for record in sparse_support(world.observations)}
        sparse.append([float(row.identity in chosen) for row in world.observations])
    support = torch.cat((full, torch.tensor(sparse)), dim=0)
    return tuple(torch.cat((value, value), dim=0) for value in dense), support


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--audit", type=Path)
    args = parser.parse_args()
    signal.alarm(300)
    started = monotonic()
    torch.set_num_threads(2)
    original = RelationMemory().eval()
    original.load_state_dict(load_file(args.baseline), strict=True)
    if args.audit:
        candidate = RelationMemory().eval()
        candidate.load_state_dict(load_file(args.audit), strict=True)
        log, run, split = None, 214, "audit"
    else:
        examples, support = training_examples([World("training", i) for i in range(384)])
        candidate, log = fit(examples, relational=True, support_mass=support)
        save_file(candidate.state_dict(), args.output)
        run, split = 212, "shift"
    models = {"original": original, "supportAugmented": candidate}
    sparse = evaluate(models, f"sparse-{split}", 96, target=True, select_support=sparse_support)
    dense = evaluate(models, f"dense-{split}", 96, target=True)
    gain = sparse["arms"]["original"]["brier"] - sparse["arms"]["supportAugmented"]["brier"]
    regress = dense["arms"]["supportAugmented"]["brier"] - dense["arms"]["original"]["brier"]
    with (args.audit or args.output).open("rb") as weights:
        digest = file_digest(weights, "sha256").hexdigest()
    sparse_brier = sparse["arms"]["supportAugmented"]["brier"]
    improvement = gain >= 0.03 if run == 212 else sparse_brier <= 0.005 and gain >= sparse["arms"]["original"]["brier"] / 2
    print(json.dumps({"run": run, "seed": SEED, "seconds": monotonic() - started, "training": log,
                      "sparse": sparse, "dense": dense, "sparseGain": gain, "denseRegression": regress,
                      "artifactSha256": digest, "decision": "keep" if improvement and regress < 0.02 else "discard"}, indent=2))


if __name__ == "__main__":
    main()
