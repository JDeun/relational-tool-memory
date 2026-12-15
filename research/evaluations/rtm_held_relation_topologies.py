"""Evaluate protected transfer on tool policies whose function shapes were held out."""

import argparse
import gzip
import json
import sys
from contextlib import ExitStack
from functools import cache, partial
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import rtm_cross_tool_field_alignment as study
import rtm_grouped_memory_training as grouped
import rtm_six_field_acquisition as base
import torch
from rtm_connected_acquisition import load
from rtm_connected_memory import ConnectedMemory, encode
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_multi_field_memory import save_model
from safetensors.torch import load_file
from torch.nn.functional import binary_cross_entropy_with_logits

RUN = 581
NAMESPACE = "rtm/581/held-four-field-topology"
SEED, EXAMPLES, UPDATES = 58101, 4800, 1200
TRAIN_SHAPES = ("all_pairs_differ", "any_pair_both")
HELD_SHAPES = ("exactly_one_pair_both", "switch_xor")
NOVEL_SHAPES = ("xor_or_and", "switch_and")
MODE_PRIOR = np.array((1 / 6, 1 / 6, 1 / 6, .5))
NOISE = .02
ARMS = ("trainedTarget", "trainedMixture", "trainedProtected", "frozenProtected", "kernelProtected",
        "knownGrammar", "heldGrammarReference")
POINTS = np.arange(64)
XOR = np.array([i.bit_count() for i in range(64)])[np.bitwise_xor.outer(POINTS, POINTS)]


class CompoundPolicy:
    def __init__(self, shape, fields, flips, inverse):
        self.shape, self.fields, self.flips, self.inverse = shape, fields, flips, inverse

    def combine(self, a, b, c, d):
        if self.shape == TRAIN_SHAPES[0]:
            return (a ^ b) & (c ^ d)
        if self.shape == TRAIN_SHAPES[1]:
            return (a & b) | (c & d)
        if self.shape == HELD_SHAPES[0]:
            return (a & b) ^ (c & d)
        if self.shape == HELD_SHAPES[1]:
            return (b & ~a) | (a & (c ^ d))
        if self.shape == NOVEL_SHAPES[0]:
            return (a ^ b) | (c & d)
        if self.shape == NOVEL_SHAPES[1]:
            return (a & b & c) | (~a & d)
        raise ValueError(self.shape)

    def outcome(self, point):
        values = [((point >> field) & 1) ^ flip for field, flip in zip(self.fields, self.flips, strict=True)]
        return self.combine(*values) ^ self.inverse

    def sqlite_condition(self):
        a, b, c, d = [f"(1-x{field})" if flip else f"x{field}"
                      for field, flip in zip(self.fields, self.flips, strict=True)]
        results = {
            TRAIN_SHAPES[0]: f"(({a} <> {b}) AND ({c} <> {d}))",
            TRAIN_SHAPES[1]: f"(({a} AND {b}) OR ({c} AND {d}))",
            HELD_SHAPES[0]: f"(({a} AND {b}) <> ({c} AND {d}))",
            HELD_SHAPES[1]: f"(CASE WHEN {a} THEN ({c} <> {d}) ELSE {b} END)",
            NOVEL_SHAPES[0]: f"(({a} <> {b}) OR ({c} AND {d}))",
            NOVEL_SHAPES[1]: f"(CASE WHEN {a} THEN ({b} AND {c}) ELSE {d} END)",
        }
        return f"({results[self.shape]} = {self.inverse})"


@cache
def catalogue(shape):
    unique = {}
    for fields in permutations(range(6), 4):
        for flag in range(32):
            policy = CompoundPolicy(shape, fields, tuple((flag >> i) & 1 for i in range(4)), flag >> 4)
            transformed = ((POINTS[:, None] >> fields) & 1) ^ policy.flips
            truth = (policy.combine(*transformed.T) ^ policy.inverse).astype(np.uint8)
            unique.setdefault(bytes(truth), policy)
    return unique


def catalogues(*, extra=()):
    tables = [{bytes(row.astype(np.uint8)) for row in base.TRUTH}]
    shapes = (*TRAIN_SHAPES, *HELD_SHAPES, *extra)
    for shape in shapes:
        group = set(catalogue(shape))
        assert all(group.isdisjoint(other) for other in tables)
        tables.append(group)
    return dict(zip(("original", *shapes), map(len, tables), strict=True))


def held_shape(episode, shapes=HELD_SHAPES):
    return shapes[(episode % study.SITES // len(base.TOOLS)) % len(shapes)]


@cache
def world(episode, namespace=NAMESPACE, *, shapes=HELD_SHAPES):
    panel, site = divmod(episode, study.SITES)
    rng = Random(f"{namespace}/held/{episode}")
    target_shape = held_shape(episode, shapes)
    source_shape = rng.choice(shapes) if panel == len(study.TABLES) else target_shape
    source = rng.choice(tuple(catalogue(source_shape).values()))
    target = rng.choice(tuple(catalogue(target_shape).values())) if panel == len(study.TABLES) else source
    src_kind = site % len(base.TOOLS)
    dst_kind = (src_kind + 1 + (site // len(base.TOOLS)) % 3) % len(base.TOOLS)
    return panel, source, target, src_kind, dst_kind, tuple(rng.sample(base.PROBES, 3)), tuple(rng.sample(base.QUESTIONS, 10))


def provider(role, *, episode, sequence, namespace=NAMESPACE, shapes=HELD_SHAPES, **options):
    point = sum(int(options.get(field, False)) << index for index, field in enumerate(study.FIELDS[role]))
    panel, source, target, src_kind, dst_kind, _, _ = world(episode, namespace, shapes=shapes)
    if role == "source":
        result = base.native(src_kind, source, point, episode * 256 + sequence)
    else:
        mapped = int(study.TABLES[panel, point]) if panel < len(study.TABLES) else point
        result = base.native(dst_kind, target, mapped, episode * 256 + sequence)
    return {"rejected": result, "receipt": study.receipt_hash(role, episode, point, sequence, result, namespace)}


def training_data():
    train_policies = [tuple(catalogue(shape).values()) for shape in TRAIN_SHAPES]
    groups = {size: ([], [], [], []) for size in range(4, 14)}
    for episode in range(EXAMPLES):
        rng = Random(f"{NAMESPACE}/train/{SEED}/{episode}")
        size = 4 + (episode // 3) % 10
        category = episode % 3
        if category:
            rule = rng.choice(train_policies[category - 1])
        else:
            family = rng.choices(base.FAMILIES, weights=base.WEIGHTS[0], k=1)[0]
            rule = rng.choice(family)
        support = list(base.INITIAL)
        support.extend(rng.sample(base.PROBES, min(size - 4, 6)))
        off_axis = tuple(point for point in range(64) if point not in support)
        support.extend(rng.sample(off_axis, size - len(support)))
        requests = rng.sample([point for point in base.QUESTIONS if point not in support], 8)
        for buffer, values in zip(groups[size], (support, [rule.outcome(point) for point in support], requests,
                                                [rule.outcome(point) for point in requests]), strict=True):
            buffer.append(values)
    return groups


def fit(directory, frozen_model, device, release):
    directory.mkdir(parents=True, exist_ok=True)
    groups = training_data()
    tensors = {}
    for size, (points, labels, queries, results) in groups.items():
        batch = encode(np.array(points), np.array(labels), np.array(queries))
        tensors[size] = (batch.to(device), torch.tensor(results, dtype=torch.float32, device=device))
    model = ConnectedMemory(True).to(device)
    model.load_state_dict(frozen_model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(SEED)
    trace = []
    model.train()
    for step in range(UPDATES):
        batch, results = tensors[4 + step % 10]
        subset = torch.randint(len(batch), (32,), generator=rng).to(device)
        loss = binary_cross_entropy_with_logits(model.read_encoded(batch[subset]), results[subset])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 99:
            trace.append(float(loss.detach()))
    file = save_model(model, directory, "connected")
    record = {"release": release, "examples": EXAMPLES, "updates": UPDATES, "seed": SEED,
              "sha256": sha256(file.read_bytes()).hexdigest(), "trainShapes": TRAIN_SHAPES,
              "uniqueFunctionTables": catalogues(), "lossEvery100": trace,
              "device": str(torch.device(device)), "torch": str(torch.__version__)}
    (directory / "training.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def load_candidate(directory):
    record = json.loads((directory / "training.json").read_text())
    file = directory / "connected.safetensors"
    assert sha256(file.read_bytes()).hexdigest() == record["sha256"]
    model = ConnectedMemory(True).eval()
    model.load_state_dict(load_file(file))
    return model, record


def comparison_bank(shapes, *, include_original):
    raw = [np.stack([np.frombuffer(row, dtype=np.uint8) for row in catalogue(shape)]) for shape in shapes]
    weights = [np.full(len(values), 1. / len(values)) for values in raw]
    if include_original:
        raw.insert(0, base.TRUTH)
        weights.insert(0, base.distribution(base.WEIGHTS[0]))
    truth = np.concatenate(raw).astype(np.float64)
    return truth, np.concatenate(weights) / len(raw), np.vstack([truth[:, mapping] for mapping in study.TABLES] + [truth])


def posterior(bank, source, target, *, noise, mode_prior=MODE_PRIOR):
    truth, prior, target_rules = bank
    source_posterior = prior.copy()
    for point, outcome in source:
        source_posterior *= np.where(truth[:, point] == outcome, 1 - noise, noise)
    source_posterior /= source_posterior.sum()
    belief = np.concatenate([weight * source_posterior for weight in mode_prior[:-1]] + [mode_prior[-1] * prior])
    for point, outcome in target:
        belief *= np.where(target_rules[:, point] == outcome, 1 - noise, noise)
    total = belief.sum()
    return belief / total if total else None


def plan(bank, source, target, queries, options):
    belief = posterior(bank, source, target, noise=NOISE)
    outcomes = bank[2][:, options]
    masses = belief @ outcomes
    predictions = bank[2][:, queries]
    mean_before = belief @ predictions
    branch_joint = (outcomes.T * belief) @ predictions
    variances = []
    for yes, yes_joint in zip(masses, branch_joint, strict=True):
        total = 0.
        for mass, joint in ((yes, yes_joint), (1 - yes, mean_before - yes_joint)):
            if mass > 1e-12:
                rate = joint / mass
                total += mass * float(np.mean(rate * (1 - rate)))
        variances.append(total)
    return min(zip(variances, options, strict=True), key=lambda item: (round(item[0], 9), item[1]))[1]


def kernel(support, queries):
    indices, values = zip(*support, strict=True)
    weights = np.exp(-XOR[np.ix_(queries, indices)])
    return (.25 + weights @ values) / (.5 + weights.sum(axis=1))


def transfer_components(read, source, target, queries):
    likelihood = MODE_PRIOR.copy()
    variant_predictions = []
    mappings = (*study.TABLES, POINTS)
    for index, mapping in enumerate(mappings):
        known = dict(source) if index < len(study.TABLES) else {}
        for point, value in target:
            moved = int(mapping[point])
            if moved in known:
                if known[moved] != value:
                    likelihood[index] = 0.
                    break
            else:
                forecast = read(tuple(sorted(known.items())), (moved,))[0] if known else .5
                forecast = np.clip(forecast, .01, .99)
                likelihood[index] *= forecast if value else 1 - forecast
                known[moved] = value
        if likelihood[index] == 0.:
            variant_predictions.append(np.zeros(len(queries)))
        else:
            points = tuple(int(mapping[point]) for point in queries)
            predicted = read(tuple(sorted(known.items())), points)
            variant_predictions.append([known.get(point, estimate) for point, estimate in zip(points, predicted, strict=True)])
    return likelihood / likelihood.sum(), np.array(variant_predictions)


def transfer(read, source, target, queries):
    likelihood, variants = transfer_components(read, source, target, queries)
    target_only = variants[-1]
    mixture = likelihood @ variants
    protected = mixture if round(float(likelihood[-1]), 6) <= 1 / 3 else target_only
    return target_only, mixture, protected, likelihood


def forecast(trained, frozen, bank, reference, _model, _prior, source, target, queries, _source_values):
    target_only, mixture, protected, evidence = transfer(trained, source, target, queries)
    frozen_protected = transfer(frozen, source, target, queries)[2]
    kernel_protected = transfer(kernel, source, target, queries)[2]
    direct = posterior(bank, source, target, noise=NOISE) @ bank[2][:, queries]
    oracle_belief = posterior(reference, source, target, noise=0., mode_prior=np.full(4, .25))
    oracle = oracle_belief @ reference[2][:, queries] if oracle_belief is not None else np.full(len(queries), .5)
    values = (target_only, mixture, protected, frozen_protected, kernel_protected, direct, oracle)
    return dict(zip(ARMS, (tuple(value.tolist()) for value in values), strict=True)), tuple(evidence.tolist())


def summary(rows):
    report = {}
    for group in ("all", *study.MODES, *HELD_SHAPES):
        subset = [row for row in rows if group in ("all", row["panel"], held_shape(row["episode"]))]
        losses = {arm: [mean((prediction - label["rejected"]) ** 2 for prediction, label in
                             zip(row["predictions"][arm], row["outcomes"], strict=True))
                        for row in subset] for arm in ARMS}
        comparisons = {}
        for arm in ARMS:
            if arm != "trainedProtected":
                differences = [a - b for a, b in zip(losses[arm], losses["trainedProtected"], strict=True)]
                comparisons[arm] = {"gain": mean(differences), "interval": grouped.confidence_interval(differences)}
        report[group] = {"policies": len(subset), "scores": {arm: mean(values) for arm, values in losses.items()},
                         "protectedOver": comparisons, "transferred": sum(round(row["alignment"][-1], 6) <= 1 / 3 for row in subset)}
    return report


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for phase in ("train", "evaluate", "stdio"):
        modes.add_argument(f"--{phase}", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--role", choices=study.ROLES)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, args.role), name=f"Held relation {args.role}", structured=True,
                      payload_model=study.PROBES[args.role])
        return
    models, baseline = load(args.baseline)
    frozen = models["connected"]
    if args.train:
        fit(args.weights, frozen, args.device, args.release)
        return
    candidate, training = load_candidate(args.weights)
    catalogues()
    bank = comparison_bank(TRAIN_SHAPES, include_original=True)
    reference = comparison_bank(HELD_SHAPES, include_original=False)
    read_forecast = partial(forecast, partial(base.neural_predict, candidate), partial(base.neural_predict, frozen),
                            bank, reference)
    metadata = {**baseline, "models": {"connected": training}}
    evaluate = partial(study.evaluate, candidate, metadata, namespace=NAMESPACE, read_forecast=read_forecast,
                       report_summary=summary, run_number=RUN, primary="trainedProtected", describe_world=world,
                       target_action=partial(plan, bank))
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        calls = {role: dict.fromkeys(("openapi", "mcp"), lambda req, r=role: provider(r, **req)) for role in study.ROLES}
        result = evaluate(calls, original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with ExitStack() as stack:
        calls = {
            role: {
                "openapi": stack.enter_context(persistent_http_tool(
                    publication=study.publication(role), provider=partial(provider, role), endpoint=study.ROUTES[role])),
                "mcp": stack.enter_context(grouped.mcp_tool(__file__, arguments=("--role", role), structured=True)),
            } for role in study.ROLES
        }
        result = evaluate(calls, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
