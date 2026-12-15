"""Learn compositional scores and condition them on executed failure outcomes."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rtm_model.memory import CAPABILITIES, WIDTH, State
from rtm_typed_failure_training import (
    BATCH, CELLS, DEVELOPMENT, FEATURES, GATES, ISOLATED, JOINT, KNOWN_GATES, NAMES, OUTCOMES,
    SEED, STEPS, TARGETS, TypedFailureMemory, development, digest, feature, generate, policy_outcome,
    restore as restore_raw, validate_feature,
)

RUN = 509
POLICIES = tuple(product(GATES, GATES, ISOLATED))
FACTORS = torch.tensor([[*(int(bool(syntax & (1 << cell))) for cell in CELLS),
                         *(int(bool(limit & (1 << cell))) for cell in CELLS), int(priority == 2)]
                        for syntax, limit, priority in POLICIES], dtype=torch.float32)
BEHAVIOR = torch.tensor([[policy_outcome(policy, cell, faults) for policy in POLICIES]
                         for cell, faults in product(CELLS, range(4))])


def request_index(descriptors):
    low_cell, high_cell, low_fault, high_fault = descriptors[..., CAPABILITIES:].long().unbind(-1)
    return 4 * (low_cell + 2 * high_cell) + low_fault + 2 * high_fault


def allowed(descriptors, outcomes, queries, behavior, *, typed):
    actual = behavior[request_index(descriptors)]
    if not typed:
        actual, outcomes = actual != 0, outcomes != 0
    same_tool = (queries[..., :CAPABILITIES] @ descriptors[..., :CAPABILITIES].transpose(-2, -1)).bool()
    agrees = (actual == outcomes.unsqueeze(-1)).unsqueeze(1)
    return (agrees | ~same_tool.unsqueeze(-1)).all(dim=2)


class GroundedFailureMemory(TypedFailureMemory):
    def __init__(self, *, typed=True, relational=True, grounded=True):
        super().__init__(typed=typed, relational=relational)
        self.grounded = grounded
        self.read[-1] = nn.Linear(WIDTH, FACTORS.shape[1])
        self.register_buffer("factors", FACTORS, persistent=False)
        self.register_buffer("behavior", BEHAVIOR, persistent=False)

    @torch.inference_mode()
    def predict(self, descriptors):
        descriptors = tuple(descriptors)
        for descriptor in descriptors:
            validate_feature(descriptor)
        reference = self.key.weight
        requests = reference.new_tensor(descriptors).reshape(1, -1, FEATURES)
        probes = reference.new_tensor([feature(row[:CAPABILITIES].index(1), 0, JOINT)
                                       for row in descriptors]).reshape(1, -1, FEATURES)
        scores = reference.new_zeros((len(descriptors), len(POLICIES)))
        if self._events:
            state = State(*(getattr(self, f"_state_{name}") for name in State._fields))
            scores = self.read_state(state, probes)[0] @ self.factors.T
            if self.grounded:
                records = sorted(self._events.values(), key=lambda row: row.identity)
                outcomes = reference.new_tensor([[row.outcome for row in records]])
                mask = allowed(state.descriptors, outcomes, probes, self.behavior, typed=self.typed)[0]
                scores = scores.masked_fill(mask.any(dim=-1, keepdim=True) & ~mask, -torch.inf)
        probabilities = scores.softmax(dim=-1)
        consequences = self.behavior[request_index(requests)[0]]
        outcomes = torch.nn.functional.one_hot(consequences, len(OUTCOMES)).to(probabilities)
        return (probabilities.unsqueeze(-1) * outcomes).sum(dim=1).tolist()


def training_tables():
    descriptors, labels, _, _ = development()
    targets = [TARGETS[number % len(TARGETS)] for number in range(DEVELOPMENT)]
    queries = torch.tensor([[feature(target, 0, JOINT)] for target in targets], dtype=torch.float32)
    policies = [generate(number, novel=False, split="development")[target] for number, target in enumerate(targets)]
    indices = [POLICIES.index(policy) for policy in policies]
    target_behavior = BEHAVIOR[:, indices].T
    same_behavior = (target_behavior[:, :, None] == BEHAVIOR).all(dim=1)
    masks = {typed: allowed(descriptors, labels, queries, BEHAVIOR, typed=typed)[:, 0] for typed in (True, False)}
    assert same_behavior.any(1).all() and all(not (same_behavior & ~mask).any() for mask in masks.values())
    return descriptors, labels, queries, same_behavior, masks


def fit(name, tables, device):
    torch.manual_seed(SEED)
    memory = GroundedFailureMemory(typed=name != "collapsed", relational=name != "events").to(device)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=.003)
    sampler = torch.Generator().manual_seed(SEED)
    points, outcomes, queries, matching, masks = tables
    admitted = masks[memory.typed].to(device)
    groups = torch.arange(points.shape[1], device=device).expand(BATCH, -1)
    points, outcomes, queries, matching = (tensor.to(device) for tensor in (points, outcomes, queries, matching))
    losses = []
    for iteration in range(STEPS):
        indices = torch.randint(len(points), (BATCH,), generator=sampler).to(device)
        labels = outcomes[indices]
        mass = points.new_ones(labels.shape)
        optimizer.zero_grad(set_to_none=True)
        scores = memory(points[indices], labels, mass, groups, queries[indices])[:, 0] @ memory.factors.T
        eligible = scores.masked_fill(~admitted[indices], -torch.inf).logsumexp(-1)
        compatible = scores.masked_fill(~matching[indices], -torch.inf).logsumexp(-1)
        loss = (eligible - compatible).mean()
        loss.backward()
        optimizer.step()
        if iteration in (0, 199, 399, 599, STEPS - 1):
            losses.append(float(loss.detach()))
    assert all(torch.isfinite(parameter).all() for parameter in memory.parameters())
    return memory.cpu().eval().requires_grad_(False), losses


def train(device, root, release):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The CUDA training environment is unavailable.")
    torch.set_num_threads(1)
    tables = training_tables()
    root.mkdir(parents=True, exist_ok=True)
    losses, parameters, hashes = {}, {}, {}
    for name in NAMES:
        memory, losses[name] = fit(name, tables, device)
        parameters[name] = sum(parameter.numel() for parameter in memory.parameters())
        path = root / f"rtm-transfer-{RUN}-{name}.safetensors"
        save_file(memory.state_dict(), path)
        hashes[name] = digest(path)
    assert len(set(parameters.values())) == 1
    metadata = {"run": RUN, "releaseCommit": release, "trainingDevice": device, "observedOutcomes": OUTCOMES,
                "developmentWorlds": DEVELOPMENT, "knownGates": KNOWN_GATES, "updates": STEPS, "seed": SEED,
                "policies": len(POLICIES), "factors": FACTORS.shape[1], "loss": losses, "batchSize": BATCH,
                "parameters": parameters, "weightSha256": hashes}
    (root / f"rtm-transfer-{RUN}-training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def restore(root):
    metadata = json.loads((root / f"rtm-transfer-{RUN}-training.json").read_text())
    assert metadata["run"] == RUN and metadata["knownGates"] == list(KNOWN_GATES)
    assert metadata["developmentWorlds"] == DEVELOPMENT and metadata["updates"] == STEPS and metadata["seed"] == SEED
    assert metadata["policies"] == len(POLICIES) and metadata["factors"] == FACTORS.shape[1]
    assert metadata["observedOutcomes"] == list(OUTCOMES)
    models = {}
    for name in NAMES:
        path = root / f"rtm-transfer-{RUN}-{name}.safetensors"
        assert digest(path) == metadata["weightSha256"][name]
        memory = GroundedFailureMemory(typed=name != "collapsed", relational=name != "events").eval().requires_grad_(False)
        memory.load_state_dict(load_file(path), strict=True)
        models[name] = memory
    ungrounded = GroundedFailureMemory(grounded=False).eval().requires_grad_(False)
    ungrounded.load_state_dict(models["typed"].state_dict(), strict=True)
    raw, raw_metadata = restore_raw(root)
    return {**models, "ungrounded": ungrounded, "raw508": raw["typed"]}, {**metadata, "raw508": raw_metadata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    if args.device:
        result = train(args.device, args.weights, args.release_commit)
    else:
        from rtm_typed_failure_transfer import held_worlds, run

        result = run(args.release_commit, args.weights, loader=restore,
                     held=held_worlds(start=110000, seed="rtm/509/held-worlds"), run_id=RUN)
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
