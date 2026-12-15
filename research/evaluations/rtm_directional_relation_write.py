"""Isolate the signed condition/outcome contrast in the learned relationship writer."""

import argparse
from contextlib import closing
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from safetensors.torch import save_file
import torch
from torch import nn

from rtm_discovered_learned_memory import policy_source
from rtm_function_worlds import QUERIES, descriptor
from rtm_gated_discovered_memory import native_variant
from rtm_model.memory import CAPABILITIES, FEATURES, SLOTS, WIDTH, Observation, RelationMemory, State
from rtm_model.qwen import PersistentRTM
from rtm_train_discovered_memory import evaluate, fit, training


def pair_features(first, second, before, after, *, directional):
    delta = first - second
    contrast = delta * (before - after).unsqueeze(-1) if directional else torch.zeros_like(delta)
    return torch.cat((first + second, delta.abs(), (before + after).unsqueeze(-1),
                      (before - after).abs().unsqueeze(-1), contrast), dim=-1)


class DirectionalMemory(RelationMemory):
    def __init__(self, *, relational, directional=True):
        super().__init__(relational=relational)
        self.write[0] = nn.Linear(3*FEATURES+2, WIDTH*2)
        self.directional = directional

    def address_weights(self, addresses, descriptors):
        return addresses.softmax(dim=-1)

    def write_state(self, descriptors, outcomes, mass, groups):
        keys = self.key(descriptors).tanh()
        values = self.experience(torch.cat((descriptors, outcomes.unsqueeze(-1)), dim=-1))
        i, j = torch.triu_indices(descriptors.shape[1], descriptors.shape[1], 1, device=descriptors.device)
        first, second = descriptors[:, i], descriptors[:, j]
        delta = (first-second).abs()
        between_groups = groups[:, i] != groups[:, j]
        eligible = ((delta[..., :CAPABILITIES].sum(-1) == 0) & between_groups
                    & (first[..., -1] == 1) & (second[..., -1] == 1)
                    & (delta[..., CAPABILITIES:CAPABILITIES+2].sum(-1) == 1))
        pair_mass = mass[:, i] * mass[:, j] * eligible
        contrasts = ((delta[..., CAPABILITIES:CAPABILITIES+2] * pair_mass.unsqueeze(-1)).sum(dim=1) > 0)
        pairs = pair_features(first, second, outcomes[:, i], outcomes[:, j], directional=self.directional)
        addresses, content = self.write(pairs).split((SLOTS, WIDTH), dim=-1)
        amounts = self.address_weights(addresses, first) * pair_mass.unsqueeze(-1)
        relations = amounts.transpose(1, 2) @ content / (amounts.sum(dim=1).unsqueeze(-1) + .05)
        return State(descriptors, mass, keys, values, relations, contrasts)


def mathematical_check():
    features = torch.tensor(QUERIES, dtype=torch.float32)
    rows = torch.tensor(tuple(product(range(len(QUERIES)), range(len(QUERIES)), (0, 1), (0, 1))))
    i, j, a, b = rows.unbind(1)
    left, right, first, second = features[i], features[j], a.float(), b.float()
    directed = pair_features(left, right, first, second, directional=True)
    reversed_pair = pair_features(right, left, second, first, directional=True)
    old = pair_features(left, right, first, second, directional=False)
    changed = pair_features(left, right, second, first, directional=True)
    assert torch.equal(directed, reversed_pair)
    assert torch.equal(old, pair_features(left, right, second, first, directional=False))
    responsive = (first != second) & (i != j)
    assert torch.equal((directed != changed).any(-1), responsive)
    return {"exhaustive": len(rows), "orientation_distinguishes": int(responsive.sum())}


def replay_check(memory):
    examples = (Observation("quiet", "one", descriptor(0, 0, 0, 1), 0),
                Observation("busy", "two", descriptor(0, 1, 0, 1), 1))
    memory.replace_observations(examples)
    original = memory._state_relations.clone()
    before = memory.predict(QUERIES)
    memory.correct(replace(examples[1], rejected=0))
    assert not torch.equal(memory._state_relations, original)
    memory.correct(examples[1])
    assert torch.equal(memory._state_relations, original)
    memory.replace_observations(reversed(examples))
    assert torch.equal(memory._state_relations, original) and memory.predict(QUERIES) == before


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    start = monotonic()
    audit = mathematical_check()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    labels, support = training(device)
    cand, log = fit(device, relational=True, labels=labels, support=support, architecture=DirectionalMemory)
    reference, control = fit(device, relational=True, labels=labels, support=support,
                             architecture=lambda relational: DirectionalMemory(relational=relational, directional=False))
    replay_check(cand)
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="directional-334", warmup=False)
    with closing(policy_source()) as db:
        rows = [evaluate(model, cand, reference, db, number, split="directional-334-physical", execute_tool=native_variant)
                for number in range(24)]
    reports = {name: {arm: mean(row["scores"][arm] for row in cohort) for arm in rows[0]["estimates"]}
               for name, cohort in (("shared", [row for row in rows if row["shared_policy"]]),
                                    ("different", [row for row in rows if not row["shared_policy"]]), ("all", rows))}
    # The comparison uses the same writer and zeroes only the added signed features.
    passed = (reports["all"]["ablated"] - reports["all"]["trained"] >= .01
              and all(reports[key]["trained"] - reports[key]["ablated"] <= .02 for key in ("shared", "different")))
    if passed:
        save_file(cand.state_dict(), args.candidate)
    print(json.dumps({"run": 334, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "parameters_per_arm": sum(p.numel() for p in cand.parameters()), "orientation_audit": audit,
                      "exact_correction_and_replay": True, "training_device": str(device), "loss": {"signed": log, "unsigned": control},
                      "reports": reports, "heldout": sum(row["heldout"] for row in rows), "rows": rows,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
