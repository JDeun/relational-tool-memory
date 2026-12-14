"""Train and ablate relation writes on variable support, with physical-parser holdouts."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from rtm_discovered_learned_memory import PROFILES, execute, measures, policy_source
from rtm_function_worlds import QUERIES, descriptor
from rtm_model.memory import Observation, RelationMemory
from rtm_model.qwen import PersistentRTM
from rtm_unlogged_conditions import brier


STEPS = 600
BATCH = 24
SEED = 33119
CONTROLS = ((0, 0), (1, 0), (0, 1), (1, 1))
SUPPORT = tuple((query[:4].index(1), CONTROLS.index(query[4:6]), query[6]) for query in QUERIES)


def episode(split, index):
    rng = Random(f"rtm/331/{split}/{index}")
    start = tuple(rng.randrange(2) for _ in range(4))
    origin = rng.choice(CONTROLS[1:])
    common = bool(index % 2)
    alternatives = [flags for flags in CONTROLS if flags != origin]
    effects = (origin, origin, *(origin if common else rng.choice(alternatives) for _ in range(2)))
    support = {(kind, 0, malformed) for kind in range(4) for malformed in (0, 1)}
    for kind in (0, 1):
        support.update((kind, profile, 1) for profile in (1, 2))
        if rng.randrange(2):
            support.add((kind, 3, 1))
    for kind in (2, 3):
        for profile in rng.sample((1, 2), (index + kind) % 3):
            support.add((kind, profile, 1))
    return start, effects, support, common


def simulated(start, effects, query):
    kind = query[:4].index(1)
    a, b, malformed = query[4:]
    u, v = effects[kind]
    return malformed & (start[kind] ^ (a & u) ^ (b & v))


def training(device):
    episodes = [episode("training", index) for index in range(768)]
    labels = torch.tensor([[simulated(start, effects, query) for query in QUERIES] for start, effects, _, _ in episodes],
                          dtype=torch.float32, device=device)
    support = torch.tensor([[sample in mask for sample in SUPPORT] for _, _, mask, _ in episodes], device=device)
    # Unseen combinations receive the training loss. Every row belonging to an absent event has zero weight.
    return labels, support


def fit(device, *, relational, labels, support, architecture=RelationMemory):
    torch.manual_seed(SEED)
    theory = architecture(relational=relational).to(device)
    optimizer = torch.optim.AdamW(theory.parameters(), lr=.003)
    sampler = torch.Generator().manual_seed(SEED)
    query = torch.tensor(QUERIES, dtype=torch.float32, device=device).expand(BATCH, -1, -1)
    groups = torch.arange(len(SUPPORT), device=device).expand(BATCH, -1)
    target = torch.tensor([kind >= 2 and malformed == 1 and profile != 0 for kind, profile, malformed in SUPPORT], device=device)
    history = []
    for update in range(STEPS):
        selected = torch.randint(len(labels), (BATCH,), generator=sampler).to(device)
        seen, outcomes = support[selected], labels[selected]
        importance = (target & ~seen).float()
        optimizer.zero_grad(set_to_none=True)
        logits = theory(query, outcomes, seen.float(), groups, query)
        loss = (F.binary_cross_entropy_with_logits(logits, outcomes, reduction="none") * importance).sum() / importance.sum()
        loss.backward()
        optimizer.step()
        if update % 150 == 0 or update == STEPS-1:
            history.append(float(loss.detach()))
    assert all(torch.isfinite(value).all() for value in theory.parameters())
    return theory.eval().cpu().requires_grad_(False), history


def exact_probability(registered, start, origin, a, b, *, sharing):
    # This matched observer knows the family and the equal shared/different training mixture.
    valid = [flags for flags in CONTROLS if all(start ^ (i & flags[0]) ^ (j & flags[1]) == result
                                               for i, j, result in registered)]
    weights = [3 if sharing and flags == origin else 1 for flags in valid]
    outcomes = [start ^ (a & u) ^ (b & v) for u, v in valid]
    return sum(weight*result for weight, result in zip(weights, outcomes, strict=True))/sum(weights)


def evaluate(model, learned, ablated, db, index, *, split="physical-unseen", execute_tool=execute):
    defaults, effects, seen, common = episode(split, index)
    records, target_evidence = [], {2: [], 3: []}
    values = {}
    for offset, (kind, profile, malformed) in enumerate(sorted(seen)):
        key = f"new-observation-{index}-{offset}"
        result = execute_tool(db, kind, PROFILES[profile], malformed, defaults, effects, key)
        a, b = measures(db, PROFILES[profile])
        values[kind, a, b, malformed] = result
        records.append(Observation(key, f"execution-{offset}", descriptor(kind, a, b, malformed), result,
                                   "intervention" if profile else "observation"))
        if kind in target_evidence and malformed:
            target_evidence[kind].append((a, b, result))
    origin = (values[0, 0, 0, 1] ^ values[0, 1, 0, 1], values[1, 0, 0, 1] ^ values[1, 0, 1, 1])
    labels, queries, pooled, separate, incompatible = [], [], [], [], []
    for kind, profile in product((2, 3), (1, 2, 3)):
        if (kind, profile, 1) in seen:
            continue
        a, b = measures(db, PROFILES[profile])
        queries.append(descriptor(kind, a, b, 1))
        labels.append(execute_tool(db, kind, PROFILES[profile], 1, defaults, effects, f"untouched-{index}-{kind}-{profile}"))
        forecast = (target_evidence[kind], values[kind, 0, 0, 1], origin, a, b)
        pooled.append(exact_probability(*forecast, sharing=True))
        separate.append(exact_probability(*forecast, sharing=False))
        compatible = all(values[kind, 0, 0, 1] ^ (i & origin[0]) ^ (j & origin[1]) == actual
                         for i, j, actual in target_evidence[kind])
        incompatible.append(not compatible or len(target_evidence[kind]) == 3)
    estimates = {"pooled_exact": pooled, "separate_exact": separate}
    inputs, results = [], []
    models = {"original": model.memory, "trained": learned}
    if ablated is not None:
        models["ablated"] = ablated
    for name, memory in models.items():
        memory.replace_observations(records)
        with torch.inference_mode():
            columns, probs, supported = memory.scores(queries)
            assert supported.all()
        estimates[name + "_memory"] = probs.tolist()
        inputs.append(columns)
        results.append(probs)
    with torch.inference_mode():
        decoded = model.read_qwen(torch.cat(inputs), torch.cat(results)).tolist()
    for arm, name in enumerate(models):
        estimates[name] = decoded[arm*len(labels):(arm+1)*len(labels)]
    return {"world": index, "shared_policy": common, "heldout": len(labels), "actual_interventions": sum(row.kind == "intervention" for row in records),
            "gated_by_local_evidence": incompatible, "labels": labels, "estimates": estimates,
            "scores": {name: brier(values, labels)["brier"] for name, values in estimates.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    begin = monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    labels, support = training(device)
    trained, log = fit(device, relational=True, labels=labels, support=support)
    ablated, control_log = fit(device, relational=False, labels=labels, support=support)
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="discovered-331", warmup=False)
    with closing(policy_source()) as db:
        rows = [evaluate(model, trained, ablated, db, index) for index in range(24)]
    reports = {name: {arm: mean(row["scores"][arm] for row in cohort) for arm in rows[0]["estimates"]}
               for name, cohort in (("shared", [row for row in rows if row["shared_policy"]]),
                                    ("different", [row for row in rows if not row["shared_policy"]]), ("all", rows))}
    overall = reports["all"]
    passed = (overall["original"] - overall["trained"] >= .05 and overall["ablated"] - overall["trained"] >= .015
              and all(reports[key]["trained"] - reports[key]["pooled_exact"] <= .02 for key in ("shared", "different")))
    if passed:
        save_file(trained.state_dict(), args.candidate)
    print(json.dumps({"run": 331, "decision": "keep" if passed else "discard", "seconds": monotonic()-begin,
                      "training_device": str(device), "updates_per_arm": STEPS, "training_loss": {"trained": log, "ablated": control_log},
                      "reports": reports, "heldout": sum(row["heldout"] for row in rows),
                      "actual_interventions": sum(row["actual_interventions"] for row in rows), "rows": rows,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
