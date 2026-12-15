"""Train matched relation memories that preserve or collapse native failure types."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from random import Random

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from rtm_model.memory import CAPABILITIES, SLOTS, WIDTH, RelationMemory, State

OUTCOMES = ("accepted", "syntax", "limit")
FEATURES = 8
TARGETS = (2, 3)
KNOWN_GATES = (0, 15, 10, 12, 8, 14, 6, 7)
NOVEL_GATES = (2, 4)
GATES = KNOWN_GATES + NOVEL_GATES
CELLS = range(4)
JOINT = 3
ISOLATED = (1, 2)
DEVELOPMENT = 3072
BATCH = 32
STEPS = 800
SEED = 60508
COPY_PROBABILITY = .85
NAMES = ("typed", "collapsed", "events")


def feature(kind, cell, faults):
    return (*(int(kind == i) for i in range(CAPABILITIES)), cell & 1, cell >> 1, faults & 1, faults >> 1)


def validate_feature(value):
    if (not isinstance(value, tuple) or len(value) != FEATURES or sum(value[:CAPABILITIES]) != 1
            or any(type(element) is not int or element not in (0, 1) for element in value)):
        raise ValueError("Expected a capability, two context bits and two defect indicators.")


@dataclass(frozen=True)
class TypedObservation:
    identity: str
    group: str
    descriptor: tuple[int, ...]
    outcome: int
    kind: str = "observation"

    def __post_init__(self):
        validate_feature(self.descriptor)
        if (not isinstance(self.identity, str) or not self.identity or not isinstance(self.group, str) or not self.group
                or type(self.outcome) is not int or self.outcome not in range(len(OUTCOMES))
                or self.kind not in ("observation", "intervention")):
            raise ValueError("Expected an identified observation with a known failure type.")


class TypedFailureMemory(RelationMemory):
    def __init__(self, *, typed=True, relational=True):
        super().__init__(relational=relational)
        classes = len(OUTCOMES)
        self.typed = typed
        self.key = nn.Linear(FEATURES, 16)
        self.experience[0] = nn.Linear(FEATURES + classes, WIDTH)
        self.select = nn.Linear(FEATURES, SLOTS)
        self.write[0] = nn.Linear(2 * FEATURES + 2 * classes + FEATURES * classes, WIDTH * 2)
        self.read[0] = nn.Linear(FEATURES + 2 * WIDTH, WIDTH * 2)
        self.read[-1] = nn.Linear(WIDTH, classes)

    def write_state(self, descriptors, outcomes, mass, groups):
        types = outcomes.long() if self.typed else (outcomes != 0).long()
        labels = F.one_hot(types, len(OUTCOMES)).to(descriptors)
        keys = self.key(descriptors).tanh()
        values = self.experience(torch.cat((descriptors, labels), dim=-1))
        if self.relational:
            i, j = torch.triu_indices(descriptors.shape[1], descriptors.shape[1], 1, device=descriptors.device)
            first, second = descriptors[:, i], descriptors[:, j]
            left, right = labels[:, i], labels[:, j]
            delta = first - second
            eligible = ((groups[:, i] != groups[:, j]) & (delta[..., :CAPABILITIES].abs().sum(-1) == 0)
                        & (delta[..., CAPABILITIES:].abs().sum(-1) == 1))
            pair_mass = mass[:, i] * mass[:, j] * eligible
            entries = torch.cat((first + second, delta.abs(), left + right, (left - right).abs(),
                                 (delta.unsqueeze(-1) * (left - right).unsqueeze(-2)).flatten(-2)), dim=-1)
        else:
            pair_mass = mass
            entries = torch.cat((descriptors, 2 * descriptors - 1, labels, 1 - labels,
                                 (descriptors.unsqueeze(-1) * labels.unsqueeze(-2)).flatten(-2)), dim=-1)
        addresses, content = self.write(entries).split((SLOTS, WIDTH), dim=-1)
        amounts = addresses.softmax(-1) * pair_mass.unsqueeze(-1)
        relations = amounts.transpose(1, 2) @ content / (amounts.sum(1).unsqueeze(-1) + .05)
        contrasts = descriptors.new_zeros((len(descriptors), 2), dtype=torch.bool)
        return State(descriptors, mass, keys, values, relations, contrasts)

    @torch.no_grad()
    def replace_observations(self, observations):
        records = sorted(observations, key=lambda record: record.identity)
        if len(records) > 256 or len({record.identity for record in records}) != len(records):
            raise ValueError("Typed observations require distinct identifiers and at most 256 active records.")
        if any(not isinstance(record, TypedObservation) for record in records):
            raise ValueError("Expected a typed observation.")
        group_sizes = Counter(record.group for record in records)
        groups = {group: index for index, group in enumerate(sorted(group_sizes))}
        reference = self.key.weight
        descriptors = reference.new_tensor([record.descriptor for record in records]).reshape(1, -1, FEATURES)
        outcomes = reference.new_tensor([[record.outcome for record in records]])
        mass = reference.new_tensor([[1 / group_sizes[record.group] for record in records]])
        keys = torch.tensor([[groups[record.group] for record in records]], dtype=torch.long, device=reference.device)
        state = self.write_state(descriptors, outcomes, mass, keys)
        for name, tensor in zip(State._fields, state, strict=True):
            setattr(self, f"_state_{name}", tensor)
        self._events = {record.identity: record for record in records}
        self._revision += 1

    @torch.inference_mode()
    def predict(self, descriptors):
        descriptors = tuple(descriptors)
        for value in descriptors:
            validate_feature(value)
        query = self.key.weight.new_tensor(descriptors).reshape(1, -1, FEATURES)
        if not self._events:
            return [[1 / len(OUTCOMES)] * len(OUTCOMES) for _ in descriptors]
        state = State(*(getattr(self, f"_state_{name}") for name in State._fields))
        return self.read_state(state, query)[0].softmax(-1).tolist()


def policy_outcome(policy, cell, faults):
    syntax, limit, priority = policy
    bad_syntax = faults & 1 and syntax & (1 << cell)
    bad_limit = faults & 2 and limit & (1 << cell)
    if bad_syntax and bad_limit:
        return priority
    return 1 if bad_syntax else 2 if bad_limit else 0


def generate(number, *, novel, split):
    rng = Random(f"rtm/508/{split}/{number}")
    pool = GATES if novel else KNOWN_GATES
    origins = [tuple(rng.choice(pool) for _ in range(2)), tuple(rng.choice(pool) for _ in range(2))]
    if novel:
        syntax_source = rng.randrange(2)
        limit_source = 1 - syntax_source
        origins[syntax_source] = (rng.choice(NOVEL_GATES), origins[syntax_source][1])
        origins[limit_source] = (origins[limit_source][0], rng.choice(NOVEL_GATES))
    policies = [(*gates, rng.choice(ISOLATED)) for gates in origins]
    for _ in TARGETS:
        if not novel:
            syntax_source, limit_source = (rng.randrange(2), rng.randrange(2))
        syntax = origins[syntax_source][0] if rng.random() < COPY_PROBABILITY else rng.choice(pool)
        limit = origins[limit_source][1] if rng.random() < COPY_PROBABILITY else rng.choice(pool)
        policies.append((syntax, limit, rng.choice(ISOLATED)))
    return tuple(policies)


def seed_points(number, target):
    rng = Random(f"rtm/508/observations/{number}")
    points = [(kind, 0, 0) for kind in range(CAPABILITIES)]
    for kind in (0, 1):
        points.extend((kind, cell, JOINT) for cell in sorted(rng.sample(tuple(CELLS), 3)))
    points.append((target, rng.randrange(4), JOINT))
    return points


def development():
    evidence, outcomes, queries, truths = [], [], [], []
    for number in range(DEVELOPMENT):
        rng = Random(f"rtm/508/isolated-development/{number}")
        target = TARGETS[number % 2]
        initial = seed_points(number, target)
        inputs = [*initial, (target, rng.randrange(4), rng.choice(ISOLATED))]
        held = [(target, cell, JOINT) for cell in CELLS if (target, cell, JOINT) not in initial]
        policy = generate(number, novel=False, split="development")
        evidence.append([feature(*point) for point in inputs])
        queries.append([feature(*point) for point in held])
        outcomes.append([policy_outcome(policy[kind], cell, faults) for kind, cell, faults in inputs])
        truths.append([policy_outcome(policy[kind], cell, faults) for kind, cell, faults in held])
    return (torch.tensor(evidence, dtype=torch.float32), torch.tensor(outcomes),
            torch.tensor(queries, dtype=torch.float32), torch.tensor(truths))


def fit(name, training, device):
    torch.manual_seed(SEED)
    memory = TypedFailureMemory(typed=name != "collapsed", relational=name != "events").to(device)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=.003)
    sampler = torch.Generator().manual_seed(SEED)
    points, outcomes, queries, truths = training
    groups = torch.arange(points.shape[1], device=device).expand(BATCH, -1)
    losses = []
    for iteration in range(STEPS):
        selection = torch.randint(len(points), (BATCH,), generator=sampler).to(device)
        labels = outcomes[selection]
        mass = points.new_ones(labels.shape)
        optimizer.zero_grad(set_to_none=True)
        scores = memory(points[selection], labels, mass, groups, queries[selection])
        loss = F.cross_entropy(scores.flatten(0, 1), truths[selection].flatten())
        loss.backward()
        optimizer.step()
        if iteration in (0, 199, 399, 599, STEPS - 1):
            losses.append(float(loss.detach()))
    assert all(torch.isfinite(parameter).all() for parameter in memory.parameters())
    return memory.cpu().eval().requires_grad_(False), losses


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def train(device, root, release):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The CUDA training environment is unavailable.")
    torch.set_num_threads(1)
    training = tuple(tensor.to(device) for tensor in development())
    root.mkdir(parents=True, exist_ok=True)
    losses, parameters, hashes = {}, {}, {}
    for name in NAMES:
        memory, losses[name] = fit(name, training, device)
        parameters[name] = sum(parameter.numel() for parameter in memory.parameters())
        path = root / f"rtm-transfer-508-{name}.safetensors"
        save_file(memory.state_dict(), path)
        hashes[name] = digest(path)
    assert len(set(parameters.values())) == 1
    record = {"run": 508, "releaseCommit": release, "trainingDevice": device, "outcomes": OUTCOMES,
              "developmentWorlds": DEVELOPMENT, "knownGates": KNOWN_GATES, "updates": STEPS, "seed": SEED,
              "batchSize": BATCH, "loss": losses, "parameters": parameters, "weightSha256": hashes}
    (root / "rtm-transfer-508-training.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return record


def restore(root):
    record = json.loads((root / "rtm-transfer-508-training.json").read_text())
    assert record["run"] == 508 and record["knownGates"] == list(KNOWN_GATES) and record["outcomes"] == list(OUTCOMES)
    assert record["developmentWorlds"] == DEVELOPMENT and record["updates"] == STEPS and record["seed"] == SEED
    models = {}
    for name in NAMES:
        path = root / f"rtm-transfer-508-{name}.safetensors"
        assert digest(path) == record["weightSha256"][name]
        memory = TypedFailureMemory(typed=name != "collapsed", relational=name != "events").eval().requires_grad_(False)
        memory.load_state_dict(load_file(path), strict=True)
        models[name] = memory
    return models, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.device, args.weights, args.release_commit), indent=2, sort_keys=True))
