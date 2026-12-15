"""Learn stability against correlated repeats without changing the source normalization."""

import json

import torch
from torch.nn import functional as F

import rtm_grouped_memory_training as grouped
from rtm_class_source_memory_preflight import summarize
from rtm_query_local_experience_preflight import ConditionedExperience

DEVELOPMENT = "rtm/536/source-repeat-consistency-development"
CONSISTENCY = 0.5

def augmented_mass(descriptors, mass, groups, randomness, multiplier):
    eligible = (descriptors[..., -1] == 0) & (mass > 0)
    selected = randomness.masked_fill(~eligible, 2).argmin(dim=1, keepdim=True)
    row_positions = torch.arange(mass.shape[1], device=mass.device)
    amplify = eligible & (row_positions == selected)
    effective = mass * (1 + amplify * multiplier)
    same_source = groups[:, :, None] == groups[:, None, :]
    weight_by_source = (same_source * effective[:, None, :]).sum(dim=-1)
    return effective / weight_by_source.clamp_min(torch.finfo(mass.dtype).eps)

def train(data, device, *, strength):
    torch.manual_seed(grouped.SEED)
    model = ConditionedExperience().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    generator = torch.Generator().manual_seed(grouped.SEED)
    augmentation = torch.Generator().manual_seed(grouped.SEED + 1)
    x, y, grouped_mass, _, targets, loss_weights, groups = (tensor.to(device) for tensor in data)
    q = torch.tensor(grouped.QUERIES, dtype=torch.float32, device=device).expand(grouped.BATCH, -1, -1)
    losses = []
    for step in range(grouped.STEPS):
        batch = torch.randint(len(x), (grouped.BATCH,), generator=generator).to(device)
        xd, ym, ids, mass = x[batch], y[batch], groups[batch], grouped_mass[batch]
        randomness = torch.rand(mass.shape, generator=augmentation).to(device)
        multiplier = torch.randint(1, 17, (grouped.BATCH, 1), generator=augmentation).to(device)
        repeated = augmented_mass(xd, mass, ids, randomness, multiplier)
        optimizer.zero_grad(set_to_none=True)
        nominal = model(xd, ym, mass, ids, q)
        perturbed = model(xd, ym, repeated, ids, q)
        labels, weights = targets[batch], loss_weights[batch]
        classification = .5 * (F.binary_cross_entropy_with_logits(nominal, labels, reduction="none")
                               + F.binary_cross_entropy_with_logits(perturbed, labels, reduction="none"))
        consistent = (nominal.sigmoid() - perturbed.sigmoid()).square() * q[..., -1]
        objective = ((classification + strength * consistent) * weights).sum() / weights.sum()
        objective.backward()
        optimizer.step()
        if step % 200 == 0 or step == grouped.STEPS - 1:
            losses.append(float(objective.detach()))
    assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.write.parameters())
    return model.cpu().eval().requires_grad_(False), {"parameters": sum(p.numel() for p in model.parameters()),
                                                     "loss": losses, "consistencyStrength": strength,
                                                     "steps": grouped.STEPS, "forwardPassesPerUpdate": 2}

def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    *data, histogram = grouped.training()
    strengths = {"augmentationOnly": 0., "learnedConsistency": CONSISTENCY}
    trained = {name: train(data, torch.device("cuda"), strength=value) for name, value in strengths.items()}
    report = summarize(trained, histogram, DEVELOPMENT, "augmentationOnly", "learnedConsistency")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
