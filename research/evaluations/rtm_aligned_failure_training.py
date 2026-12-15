"""Learn a shared score for candidate correspondences between two tool inputs."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

import torch
from rtm_typed_failure_training import (
    BATCH,
    CELLS,
    COPY_PROBABILITY,
    DEVELOPMENT,
    FEATURES,
    GATES,
    ISOLATED,
    JOINT,
    NAMES,
    OUTCOMES,
    STEPS,
    TARGETS,
    TypedFailureMemory,
    digest,
    feature,
    policy_outcome,
    seed_points,
    validate_feature,
)
from safetensors.torch import load_file, save_file
from torch import nn

from rtm_model.memory import CAPABILITIES, WIDTH

RUN = 511
SEED = 60511
FREQUENCY_PSEUDOCOUNT = 128
MAPS = tuple(tuple(((cell & 1) * 2 + (cell >> 1) if swap else cell) ^ flip for cell in CELLS)
             for swap, flip in product((False, True), CELLS))
INVERSES = torch.tensor([[mapping.index(cell) for cell in CELLS] for mapping in MAPS])
MASKS = torch.tensor([[sum((mask >> src & 1) << dst for dst, src in enumerate(mapping)) for mask in range(16)]
                      for mapping in MAPS])
INVERSE_MASKS = MASKS.index_select(0, torch.tensor([MAPS.index(tuple(row)) for row in INVERSES.tolist()]))
POLICIES = tuple(product(range(16), range(16), ISOLATED))
BEHAVIOR = torch.tensor([[policy_outcome(policy, cell, faults) for policy in POLICIES]
                         for cell, faults in product(CELLS, range(4))])
SOURCE_SUPPORT = torch.tensor([syntax in GATES and limit in GATES for syntax, limit, _ in POLICIES])


def generate(number, *, novel, split):
    rng = Random(f"rtm/511/{split}/{number}")
    chart = rng.randrange(4, 8) if novel else rng.randrange(4)
    policies = [(*[rng.choice(GATES) for _ in ISOLATED], rng.choice(ISOLATED)) for _ in (0, 1)]
    transport = MASKS[chart].tolist()
    for _ in TARGETS:
        copied = [transport[policies[rng.randrange(2)][role]] if rng.random() < COPY_PROBABILITY else rng.randrange(16)
                  for role in (0, 1)]
        policies.append((*copied, rng.choice(ISOLATED)))
    return tuple(policies), chart


def request_index(descriptors):
    a, b, x, y = descriptors[..., CAPABILITIES:].long().unbind(-1)
    return 4 * (a + 2 * b) + x + 2 * y


def compatible(descriptors, outcomes, tools, *, typed):
    candidate = BEHAVIOR.to(descriptors.device)[request_index(descriptors)]
    actual = outcomes
    if not typed:
        candidate, actual = candidate != 0, actual != 0
    agrees = candidate == actual.unsqueeze(-1)
    same = descriptors[..., :CAPABILITIES].argmax(-1).unsqueeze(1) == tools.unsqueeze(-1)
    return (agrees.unsqueeze(1) | ~same.unsqueeze(-1)).all(dim=2)


def conditioned(descriptors, outcomes, targets, *, typed):
    """Return joint mass for each input correspondence and target policy."""
    batch = len(descriptors)
    sources = torch.arange(2, device=descriptors.device).expand(batch, -1)
    source_support = SOURCE_SUPPORT.to(descriptors.device)
    viable = compatible(descriptors, outcomes, sources, typed=typed) & source_support
    viable = torch.where(viable.any(dim=-1, keepdim=True), viable, source_support)
    source = viable.reshape(batch, 2, 16, 16, 2).sum(dim=-1).to(descriptors)
    source = source / source.sum(dim=(-1, -2), keepdim=True)
    inverse = INVERSE_MASKS.to(sources.device)
    mapped = source[:, :, inverse[:, :, None], inverse[:, None, :]]
    syntax = COPY_PROBABILITY * mapped.sum(dim=-1, keepdim=True)
    limit = COPY_PROBABILITY * mapped.sum(dim=-2, keepdim=True)
    fallback = (1 - COPY_PROBABILITY) / 16
    shared = COPY_PROBABILITY**2 * mapped + fallback * (syntax + limit + fallback)
    separate = (syntax[:, 0] + fallback) * (limit[:, 1] + fallback) + (syntax[:, 1] + fallback) * (limit[:, 0] + fallback)
    prior = ((shared.sum(dim=1) + separate).unsqueeze(-1).expand(-1, -1, -1, -1, 2) / 8).reshape(batch, len(MAPS), -1)
    target = compatible(descriptors, outcomes, targets[:, None], typed=typed)
    return torch.where(target.any(dim=-1, keepdim=True) & ~target, 0, prior)


def observation_tensors(records, *, dtype=torch.float32):
    rows = sorted(records, key=lambda record: record.identity)
    groups = {name: i for i, name in enumerate(sorted({row.group for row in rows}))}
    weights = Counter(record.group for record in rows)
    descriptors = torch.tensor([[row.descriptor for row in rows]], dtype=dtype).reshape(1, len(rows), FEATURES)
    outcomes = torch.tensor([[row.outcome for row in rows]], dtype=torch.long)
    mass = torch.tensor([[1 / weights[row.group] for row in rows]], dtype=dtype)
    identities = torch.tensor([[groups[row.group] for row in rows]], dtype=torch.long)
    return descriptors, outcomes, mass, identities


class AlignedFailureMemory(TypedFailureMemory):
    def __init__(self, *, typed=True, relational=True):
        super().__init__(typed=typed, relational=relational)
        self.read[-1] = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
        self.register_buffer("inverse_maps", INVERSES, persistent=False)
        self._aligned = None

    def align(self, descriptors, outcomes, mass, groups):
        batch, count, _ = descriptors.shape
        cells = descriptors[..., CAPABILITIES].long() + 2 * descriptors[..., CAPABILITIES + 1].long()
        shifted = self.inverse_maps[:, cells].transpose(0, 1)
        source = descriptors[..., :2].sum(dim=-1).bool()
        aligned = torch.where(source[:, None], shifted, cells[:, None])
        coordinates = torch.stack((aligned & 1, aligned >> 1), dim=-1).to(descriptors)
        chart_inputs = descriptors[:, None].expand(-1, len(MAPS), -1, -1)
        points = torch.cat((chart_inputs[..., :CAPABILITIES], coordinates, chart_inputs[..., -2:]), dim=-1)
        arguments = (tensor[:, None].expand(-1, len(MAPS), -1).reshape(batch * len(MAPS), count)
                     for tensor in (outcomes, mass, groups))
        return self.write_state(points.reshape(batch * len(MAPS), count, FEATURES), *arguments)

    def chart_scores(self, state, probes):
        queries = probes[:, None].expand(-1, len(MAPS), -1, -1)
        return self.read_state(state, queries.reshape(-1, 1, FEATURES)).reshape(len(probes), len(MAPS))

    @torch.no_grad()
    def replace_observations(self, records):
        super().replace_observations(records)
        tensors = observation_tensors(self.observations)
        self._aligned = self.align(*(tensor.to(self.key.weight.device) for tensor in tensors))

    @torch.inference_mode()
    def predict(self, descriptors):
        descriptors = tuple(descriptors)
        for descriptor in descriptors:
            validate_feature(descriptor)
        if not descriptors:
            return []
        targets = {point[:CAPABILITIES].index(1) for point in descriptors}
        if len(targets) != 1:
            raise ValueError("Expected one target tool per correspondence forecast.")
        target, = targets
        evidence, labels, mass, groups = (tensor.to(self.key.weight.device) for tensor in observation_tensors(self.observations))
        state = self._aligned if self._aligned is not None else self.align(evidence, labels, mass, groups)
        query = evidence.new_tensor([[feature(target, 0, JOINT)]])
        exact = conditioned(evidence, labels, torch.tensor([target], device=evidence.device), typed=self.typed)
        scores = self.chart_scores(state, query)[0]
        distribution = (exact[0] * scores.softmax(dim=-1).unsqueeze(-1)).sum(dim=0)
        requests = evidence.new_tensor(descriptors)
        return forecast(distribution, requests).tolist()


def forecast(distribution, requests):
    outcome = BEHAVIOR.to(requests.device)[request_index(requests)]
    probabilities = distribution / distribution.sum()
    return torch.stack([(probabilities * (outcome == label)).sum(dim=-1) for label in range(len(OUTCOMES))], dim=-1)


def development():
    evidence, labels, queries, truths, targets = [], [], [], [], []
    maps = Counter()
    for number in range(DEVELOPMENT):
        target = TARGETS[number % len(TARGETS)]
        rng = Random(f"rtm/511/development-probe/{number}")
        points = [*seed_points(number, target), (target, rng.randrange(4), rng.choice(ISOLATED))]
        policies, chart = generate(number, novel=False, split="development")
        maps[chart] += 1
        evidence.append([feature(*point) for point in points])
        labels.append([policy_outcome(policies[tool], cell, faults) for tool, cell, faults in points])
        queries.append([feature(target, 0, JOINT)])
        truths.append(POLICIES.index(policies[target]))
        targets.append(target)
    evidence = torch.tensor(evidence, dtype=torch.float32)
    labels, queries = torch.tensor(labels), torch.tensor(queries, dtype=torch.float32)
    matches = (BEHAVIOR[:, truths].T[:, :, None] == BEHAVIOR).all(dim=1)
    terms = {typed: conditioned(evidence, labels, torch.tensor(targets), typed=typed) for typed in (True, False)}
    frequencies = [maps[index] + FREQUENCY_PSEUDOCOUNT for index in range(len(MAPS))]
    assert all((prior * matches[:, None]).sum(dim=(-1, -2)).gt(0).all() for prior in terms.values())
    return evidence, labels, queries, matches, terms, frequencies


def fit(name, tables, device):
    torch.manual_seed(SEED)
    memory = AlignedFailureMemory(typed=name != "collapsed", relational=name != "events").to(device)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=.0015)
    generator = torch.Generator().manual_seed(SEED)
    evidence, labels, queries, matches, terms, _ = tables
    prior = terms[memory.typed].to(device)
    evidence, labels, queries, matches = (value.to(device) for value in (evidence, labels, queries, matches))
    groups = torch.arange(evidence.shape[1], device=device).expand(BATCH, -1)
    losses = []
    for step in range(STEPS):
        selected = torch.randint(len(evidence), (BATCH,), generator=generator).to(device)
        labels_batch = labels[selected]
        state = memory.align(evidence[selected], labels_batch, evidence.new_ones(labels_batch.shape), groups)
        scores = memory.chart_scores(state, queries[selected])
        attention = scores.softmax(dim=-1).unsqueeze(-1)
        joint = (prior[selected] * attention).sum(dim=1)
        log_likelihood = (joint * matches[selected]).sum(dim=-1).log() - joint.sum(dim=-1).log()
        loss = -log_likelihood.mean() + .01 * scores.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (0, 199, 399, 599, STEPS - 1):
            losses.append(float(loss.detach()))
    assert all(torch.isfinite(parameter).all() for parameter in memory.parameters())
    return memory.cpu().eval().requires_grad_(False), losses


def train(device, output, release):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The CUDA training environment is unavailable.")
    torch.set_num_threads(1)
    tables = development()
    output.mkdir(parents=True, exist_ok=True)
    losses, hashes, parameters = {}, {}, {}
    for name in NAMES:
        memory, losses[name] = fit(name, tables, device)
        parameters[name] = sum(parameter.numel() for parameter in memory.parameters())
        filename = output / f"rtm-transfer-{RUN}-{name}.safetensors"
        save_file(memory.state_dict(), filename)
        hashes[name] = digest(filename)
    assert len(set(parameters.values())) == 1
    metadata = {"run": RUN, "releaseCommit": release, "trainingDevice": device, "developmentWorlds": DEVELOPMENT,
                "seed": SEED, "updates": STEPS, "batchSize": BATCH, "mappingFrequencyWeights": tables[-1],
                "mappingPseudocount": FREQUENCY_PSEUDOCOUNT, "loss": losses, "parameters": parameters, "weightSha256": hashes}
    (output / f"rtm-transfer-{RUN}-training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def restore(root):
    metadata = json.loads((root / f"rtm-transfer-{RUN}-training.json").read_text())
    assert (metadata["run"], metadata["developmentWorlds"], metadata["updates"], metadata["seed"]) == (RUN, DEVELOPMENT, STEPS, SEED)
    models = {}
    for name in NAMES:
        path = root / f"rtm-transfer-{RUN}-{name}.safetensors"
        assert digest(path) == metadata["weightSha256"][name]
        model = AlignedFailureMemory(typed=name != "collapsed", relational=name != "events").eval().requires_grad_(False)
        model.load_state_dict(load_file(path), strict=True)
        models[name] = model
    return models, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.device, args.weights, args.release_commit), indent=2, sort_keys=True))
