import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import signal
from statistics import mean
from time import monotonic

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from rtm_function_worlds import QUERIES, World, capability
from rtm_model.memory import RelationMemory, State


STEPS = 900
BATCH = 24
SEED = 20701


def training(worlds):
    x = torch.tensor([[row.descriptor for row in world.observations] for world in worlds], dtype=torch.float32)
    y = torch.tensor([[row.rejected for row in world.observations] for world in worlds], dtype=torch.float32)
    targets = torch.tensor([world.labels(target=False) for world in worlds], dtype=torch.float32)
    return x, y, targets


def fit(data, *, relational, architecture=None, support_mass=None):
    torch.manual_seed(SEED)
    memory = RelationMemory(relational=relational) if architecture is None else architecture()
    optimizer = torch.optim.AdamW(memory.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(SEED)
    x, y, labels = data
    query = torch.tensor(QUERIES, dtype=torch.float32).expand(BATCH, -1, -1)
    train_mass = torch.ones((BATCH, x.shape[1]))
    groups = torch.arange(x.shape[1]).expand(BATCH, -1)
    loss_log, maximum_gradient = [], 0.0
    for step in range(STEPS):
        batch = torch.randint(len(x), (BATCH,), generator=rng)
        optimizer.zero_grad(set_to_none=True)
        mass = train_mass if support_mass is None else support_mass[batch]
        odds = memory(x[batch], y[batch], mass, groups, query)
        loss = F.binary_cross_entropy_with_logits(odds, labels[batch])
        loss.backward()
        if relational:
            gradients = [row.grad for row in memory.write.parameters()]
            assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
            maximum_gradient = max(maximum_gradient, max(float(gradient.abs().max()) for gradient in gradients))
        optimizer.step()
        if step % 100 == 0 or step == STEPS - 1:
            loss_log.append(round(loss.item(), 8))
    return memory.eval(), {"writerMaximumGradient": maximum_gradient, "loss": loss_log,
                           "updates": STEPS, "parameters": sum(p.numel() for p in memory.parameters())}


def nearest(observations, query):
    examples = [row for row in observations if row.descriptor[:4] == query[:4]]
    if not examples:
        return None
    distances = [sum(first != second for first, second in zip(row.descriptor[4:], query[4:], strict=True)) for row in examples]
    values = [row.rejected for row, distance in zip(examples, distances, strict=True) if distance == min(distances)]
    return (sum(values) + 0.5) / (len(values) + 1)


def known_mechanism(observations, query):
    defaults = {capability(row.descriptor): row.rejected for row in observations if row.descriptor[4:] == (0, 0, 1)}
    effects = {}
    for row in observations:
        first, second, malformed = row.descriptor[4:]
        if malformed and first + second == 1:
            effects[first] = row.rejected ^ defaults[capability(row.descriptor)]
    a, b, malformed = query[4:]
    return float(malformed & (defaults[capability(query)] ^ (a & effects[1]) ^ (b & effects[0])))


def score(predictions, labels):
    answered = [row is not None for row in predictions]
    return {"brier": mean(((p if p is not None else 0.5) - y) ** 2 for p, y in zip(predictions, labels, strict=True)),
            "coverage": mean(answered), "correct": sum(p is not None and int(p >= 0.5) == y
                                                        for p, y in zip(predictions, labels, strict=True))}


def evaluate(models, split, count, *, target, select_support=None):
    all_predictions = {name: [] for name in (*models, "nearest", "knownMechanism")}
    labels = []
    per_world = []
    for i in range(count):
        world = World(split, i)
        support = world.observations if select_support is None else select_support(world.observations)
        predicted = {}
        for name, model in models.items():
            model.replace_observations(support)
            predicted[name] = model.predict(QUERIES)
        predicted["nearest"] = [nearest(support, query) for query in QUERIES]
        predicted["knownMechanism"] = [known_mechanism(support, query) for query in QUERIES]
        expected = world.labels(target=target)
        labels.extend(expected)
        for name, values in predicted.items():
            all_predictions[name].extend(values)
        per_world.append({name: score(values, expected)["brier"] for name, values in predicted.items()})
    return {"worlds": count, "queries": len(labels), "arms": {name: score(values, labels) for name, values in all_predictions.items()},
            "worldBrier": per_world}


def audit(model):
    world = World("audit", 0)
    model.replace_observations(world.observations)
    original = model.predict(QUERIES)
    tensors = {name: getattr(model, f"_state_{name}").clone() for name in State._fields}
    row = next(row for row in world.observations if row.descriptor[4:] == (0, 0, 1))
    revision = model.revision
    assert model.observe(row) == revision
    model.correct(replace(row, rejected=1 - row.rejected))
    changed = model.predict(QUERIES)
    assert changed != original and not torch.equal(tensors["relations"], model._state_relations)
    model.correct(row)
    assert model.predict(QUERIES) == original
    assert all(torch.equal(value, getattr(model, f"_state_{name}")) for name, value in tensors.items())
    model.retract(row.identity)
    assert model.revision == revision + 3
    model.observe(row)
    assert model.predict(QUERIES) == original
    rebuild = RelationMemory()
    rebuild.load_state_dict(model.state_dict(), strict=True)
    rebuild.replace_observations(reversed(world.observations))
    assert rebuild.predict(QUERIES) == original
    rebuild.replace_observations([row for row in world.observations if capability(row.descriptor) != 0])
    assert rebuild.predict([query for query in QUERIES if capability(query) == 0]) == [None] * 8
    return {"repeatedDeliveryIdempotent": True, "correctionChangedLearnedState": True, "exactCorrection": True,
            "exactRetractionReread": True, "exactRebuild": True, "unseenCapabilityAbstained": True}


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a persistent RTM writer.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(300)
    started = monotonic()
    torch.set_num_threads(2)
    data = training([World("training", i) for i in range(384)])
    models, training_log = {}, {}
    for name, active in (("experience", False), ("persistent", True)):
        models[name], training_log[name] = fit(data, relational=active)
    dev = evaluate(models, "development", 72, target=False)
    final = evaluate(models, "heldout", 96, target=True)
    checks = audit(models["persistent"])
    improvement = min(final["arms"][name]["brier"] for name in ("nearest", "experience")) - final["arms"]["persistent"]["brier"]
    passed = improvement >= 0.01 and training_log["persistent"]["writerMaximumGradient"] > 0
    save_file(models["persistent"].state_dict(), args.output)
    print(json.dumps({"run": 207, "seed": SEED, "seconds": monotonic()-started,
                      "training": training_log, "development": dev, "holdout": final, "audit": checks,
                      "gain": improvement, "decision": "keep" if passed else "discard",
                      "artifactSha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
