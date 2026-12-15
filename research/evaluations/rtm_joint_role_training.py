"""Train revisable memory to read the joint policies of two related tools."""

import argparse
import json
from hashlib import file_digest
from itertools import permutations
from pathlib import Path
from random import Random

import torch
from rtm_function_worlds import QUERIES
from rtm_joint_policy_transfer import (
    ANCHOR_QUERIES,
    JointEvents,
    JointPairs,
    possible_outcomes,
)
from rtm_partial_source_transfer import partial_world
from rtm_sparse_policy_transfer import TARGETS, effects, table
from rtm_train_discovered_memory import BATCH, STEPS, SUPPORT
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from rtm_model.memory import State

DEVELOPMENT = 3072
SEED = 60505
KNOWN = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 1, 0))
ALL = tuple(permutations(range(3)))
HELD = tuple(mapping for mapping in ALL if mapping not in KNOWN)


def source_effects(sources, target, anchor):
    matches = [i for i, policy in enumerate(sources) if policy[0] == anchor]
    primary = matches[0] if len(matches) == 1 else target - 2
    main, auxiliary = effects(sources[primary]), effects(sources[1 - primary])
    return main[0], main[1], auxiliary[2]


def transformed_policies(nominal, role, rng):
    sources = nominal[:2]
    variants = []
    for target in TARGETS:
        anchor = nominal[target][0]
        plan = source_effects(sources, target, anchor)
        values = tuple(plan[index] if rng.random() < .83 else rng.randrange(2) for index in role)
        variants.append(table(anchor, values))
    return (*sources, *variants)


def evidence_mask(record):
    kind, cell, _ = record
    return kind not in TARGETS or cell == 0


class CoupledRead:
    def __init__(self, *, relational):
        super().__init__(relational=relational)
        self.interaction = nn.Sequential(nn.Linear(16, 48), nn.GELU(), nn.Linear(48, 64))

    def pair_logits(self, logits):
        interaction = self.interaction(logits.flatten(-2)).reshape(-1, 8, 8)
        return logits[:, 0, :, None] + logits[:, 1, None, :] + interaction

    @torch.inference_mode()
    def joint_tables(self, anchors):
        state = State(*(getattr(self, f"_state_{name}") for name in State._fields))
        query = self.key.weight.new_tensor([ANCHOR_QUERIES])
        mass = self.pair_logits(self.read_state(state, query))[0].flatten().softmax(0).reshape(8, 8)
        possible = possible_outcomes(torch.tensor(anchors)).int().tolist()
        return possible, mass.cpu()


class CoupledPairs(CoupledRead, JointPairs):
    pass


class CoupledEvents(CoupledRead, JointEvents):
    pass


MODELS = {"pairs": CoupledPairs, "events": CoupledEvents}


def development():
    labels, masks, target_classes = [], [], []
    for index in range(DEVELOPMENT):
        nominal, support = partial_world("role-development-505", index)
        role = KNOWN[index % len(KNOWN)]
        policy = transformed_policies(nominal, role, Random(f"rtm/505/development/{index}"))
        labels.append([policy[kind][cell] * malformed for kind, cell, malformed in SUPPORT])
        masks.append([record in support and evidence_mask(record) for record in SUPPORT])
        classes = [sum(bit << i for i, bit in enumerate(effects(policy[target]))) for target in TARGETS]
        target_classes.append(8 * classes[0] + classes[1])
    return torch.tensor(labels, dtype=torch.float32), torch.tensor(masks, dtype=torch.float32), torch.tensor(target_classes)


def fit(architecture, labels, masks, targets, device):
    torch.manual_seed(SEED)
    model = architecture(relational=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    sampler = torch.Generator().manual_seed(SEED)
    descriptors = torch.tensor(QUERIES, dtype=torch.float32, device=device).expand(BATCH, -1, -1)
    queries = torch.tensor(ANCHOR_QUERIES, dtype=torch.float32, device=device).expand(BATCH, -1, -1)
    groups = torch.arange(len(SUPPORT), device=device).expand(BATCH, -1)
    losses = []
    for iteration in range(STEPS):
        chosen = torch.randint(len(labels), (BATCH,), generator=sampler).to(device)
        optimizer.zero_grad(set_to_none=True)
        single = model(descriptors, labels[chosen], masks[chosen], groups, queries)
        loss = F.cross_entropy(model.pair_logits(single).flatten(1), targets[chosen])
        loss.backward()
        optimizer.step()
        if iteration in (0, 99, 199, 299, 399, 499, 599):
            losses.append(float(loss.detach()))
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    return model.cpu().eval().requires_grad_(False), losses


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@torch.inference_mode()
def check_hidden_labels(model, labels, masks):
    outcomes, observed = labels[:8].cpu(), masks[:8].cpu()
    descriptors = torch.tensor(QUERIES, dtype=torch.float32).expand(len(outcomes), -1, -1)
    queries = torch.tensor(ANCHOR_QUERIES, dtype=torch.float32).expand(len(outcomes), -1, -1)
    groups = torch.arange(len(SUPPORT)).expand(len(outcomes), -1)
    distorted = torch.where(observed.bool(), outcomes, 1 - outcomes)
    assert torch.equal(model(descriptors, outcomes, observed, groups, queries),
                       model(descriptors, distorted, observed, groups, queries))


def train(device, root, release):
    if device == "cuda":
        assert torch.cuda.is_available(), "This training release requires CUDA."
    torch.set_num_threads(1)
    labels, masks, targets = (value.to(device) for value in development())
    root.mkdir(parents=True, exist_ok=True)
    scores, sizes, hashes = {}, {}, {}
    for name, architecture in MODELS.items():
        model, scores[name] = fit(architecture, labels, masks, targets, device)
        check_hidden_labels(model, labels, masks)
        sizes[name] = sum(parameter.numel() for parameter in model.parameters())
        path = root / f"rtm-transfer-505-{name}.safetensors"
        save_file(model.state_dict(), path)
        hashes[name] = digest(path)
    assert len(set(sizes.values())) == 1
    record = {"run": 505, "releaseCommit": release, "trainingDevice": device, "developmentWorlds": len(labels),
              "batchSize": BATCH, "updates": STEPS, "seed": SEED, "knownPermutations": KNOWN,
              "trainingLoss": scores, "parameters": sizes, "weightSha256": hashes, "unobservedLabelsExcluded": True}
    (root / "rtm-transfer-505-training.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return record


def restore(root):
    record = json.loads((root / "rtm-transfer-505-training.json").read_text())
    assert record["run"] == 505 and record["knownPermutations"] == [list(role) for role in KNOWN]
    assert record["seed"] == SEED and record["updates"] == STEPS and record["developmentWorlds"] == DEVELOPMENT
    models = {}
    for name, architecture in MODELS.items():
        path = root / f"rtm-transfer-505-{name}.safetensors"
        assert digest(path) == record["weightSha256"][name]
        model = architecture(relational=True).eval().requires_grad_(False)
        model.load_state_dict(load_file(path), strict=True)
        models[name] = model
    return models, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.device, args.weights, args.release_commit), indent=2, sort_keys=True))
