"""Train relation memory with production-shaped observations and test held tools."""

import argparse
import base64
import json
from binascii import Error as BinaryError
from collections import Counter
from configparser import ConfigParser, DuplicateOptionError
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from time import monotonic
from xml.etree.ElementTree import ParseError, fromstring

import torch
from pydantic import BaseModel
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_function_worlds import QUERIES, World, descriptor
from rtm_learned_source_acquisition import seal
from rtm_persistent_capacity import IndependentWriter
from rtm_persistent_transfer import evaluate as legacy_evaluate
from rtm_persistent_transfer import score
from rtm_source_reading_plan import confidence_interval
from rtm_sparse_training import sparse_support
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from rtm_model.memory import Observation, RelationMemory, State

RUN = 522
SEED = 52201
TRAIN = "rtm/522/training"
HOLD = "rtm/522/native-held"
STEPS = 1200
BATCH = 32
SCOPED_TRAIN_CASES = 1536
FAMILIES = ((0, 15), (3, 5, 10, 12), (6, 9), (1, 2, 4, 7, 8, 11, 13, 14))
TRAIN_WEIGHT = ((2, 2, 5, 3), (2, 5, 2, 3), (1, 3, 2, 6), (4, 3, 4, 1))
TOOLS = ("xml", "ini", "base32", "utf16")
ROUTE = "/v3/validation"
ARMS = ("grouped", "ungrouped", "individual")


class Probe(BaseModel):
    episode: int
    profile: int
    malformed: bool
    sequence: int


API = {"openapi": "3.1.0", "info": {"title": "Read only validation", "version": "1"},
       "paths": {ROUTE: {"post": {"requestBody": {"content": {"application/json": {"schema": Probe.model_json_schema()}}}}}}}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def context(kind, cell, defect):
    return descriptor(kind, cell >> 1, cell & 1, int(defect))


def world_policy(split, number, shifted=False):
    kind = number % len(TOOLS)
    rng = Random(f"{split}/{number}")
    weights = (1, 1, 1, 1) if shifted else TRAIN_WEIGHT[kind]
    family = rng.choices(range(len(FAMILIES)), weights=weights, k=1)[0]
    mask = rng.choice(FAMILIES[family])
    hidden = rng.randrange(4)
    return kind, mask, hidden, family, weights


def layout(split, number, hidden):
    rng = Random(f"{split}/layout/{number}")
    regular = [(cell, 0, "observations", "observation") for cell in range(4)]
    repeats = [(*rng.choice(regular)[:2], "observations", "observation")
               for _ in range(2 + rng.randrange(5))]
    faults = [(cell, 1, "intervention", "intervention") if cell == (hidden ^ 3) else (cell, 1, "observations", "observation")
              for cell in range(4) if cell != hidden]
    repeated_probe = [(hidden ^ 3, 1, "observations", "observation")] if rng.randrange(2) else []
    return [*regular, *repeats, *faults, *repeated_probe]


def row_for(kind, ordinal, cell, defect, group, provenance, rejected):
    return Observation(f"exec-{ordinal:04d}", group, context(kind, cell, defect), rejected, provenance)


def native(kind, strict, malformed, sequence):
    marker = f"sample-{sequence}"
    try:
        if kind == 0:
            character = "\x01" if malformed and strict else "-"
            fromstring(f"<document>{marker}{character}</document>")
        elif kind == 1:
            ConfigParser(strict=strict).read_string(f"[entry]\nfield={marker}\n" + ("field=again\n" if malformed else ""))
        elif kind == 2:
            encoded = b"MZXQ====" + (b"!" if malformed else b"")
            base64.b32decode(encoded if strict else encoded.replace(b"!", b""))
        else:
            encoded = marker.encode("utf-16-le") + (b"\x00\xd8" if malformed else b"")
            encoded.decode("utf-16-le", errors="strict" if strict else "replace")
    except (ParseError, DuplicateOptionError, BinaryError, UnicodeDecodeError):
        return 1
    return 0


def resolve(split, *, episode: int, profile: int, malformed: bool, sequence: int):
    assert 0 <= profile < 4 and 0 <= sequence < 10000
    kind, mask, *_ = world_policy(split, episode, shifted=episode >= 128)
    rejected = native(kind, bool(mask & (1 << profile)), malformed, sequence)
    identity = sha256(f"{split}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": identity}


def take(call, split, world, cell, defect, sequence):
    result = call({"episode": world, "profile": cell, "malformed": bool(defect), "sequence": sequence})
    assert result.keys() == {"rejected", "receipt"} and type(result["rejected"]) is int and result["rejected"] in (0, 1)
    identity = sha256(f"{split}/{world}/{cell}/{defect}/{sequence}/{result['rejected']}".encode()).hexdigest()
    assert result["receipt"] == identity
    return result


def training():
    examples = []
    histogram = torch.zeros((len(TOOLS), 16), dtype=torch.int64)
    for number in range(SCOPED_TRAIN_CASES):
        kind, mask, hidden, _, _ = world_policy(TRAIN, number)
        histogram[kind, mask] += 1
        support = [row_for(kind, i, cell, defect, group, provenance, int(bool(defect and mask & (1 << cell))))
                   for i, (cell, defect, group, provenance) in enumerate(layout(TRAIN, number, hidden))]
        labels = [int(bool(defect and mask & (1 << (2 * a + b)))) if query[kind] else 0
                  for query in QUERIES for a, b, defect in (query[4:],)]
        loss_mass = [((1.0 if 2 * a + b == hidden else .5) if defect else .15) if query[kind] else 0.0
                     for query in QUERIES for a, b, defect in (query[4:],)]
        examples.append((support, labels, loss_mass))
    for number in range(384):
        world = World(f"{TRAIN}/legacy", number)
        examples.append((world.observations, world.labels(target=False), [1.] * len(QUERIES)))
        sparse = sparse_support(world.observations)
        examples.append((sparse, world.labels(target=False), [1.] * len(QUERIES)))
    width = max(len(support) for support, *_ in examples)
    descriptors, labels, groups, grouped, isolated, query_labels, query_weights = [], [], [], [], [], [], []
    for support, expected, loss_mass in examples:
        padding = width - len(support)
        identifiers = {name: i for i, name in enumerate(sorted({item.group for item in support}))}
        counts = Counter(item.group for item in support)
        descriptors.append([item.descriptor for item in support] + [QUERIES[0]] * padding)
        labels.append([item.rejected for item in support] + [0] * padding)
        groups.append([identifiers[item.group] for item in support] + [-1] * padding)
        grouped.append([1. / counts[item.group] for item in support] + [0.] * padding)
        isolated.append([1.] * len(support) + [0.] * padding)
        query_labels.append(expected)
        query_weights.append(loss_mass)
    tensors = tuple(torch.tensor(items, dtype=torch.float32) for items in
                    (descriptors, labels, grouped, isolated, query_labels, query_weights))
    return (*tensors, torch.tensor(groups), histogram)


def train(arm, data, device, *, architecture=None, objective=None):
    torch.manual_seed(SEED)
    if architecture is None:
        architecture = IndependentWriter if arm == "individual" else RelationMemory
    model = architecture().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(SEED)
    x, y, grouped, isolated, targets, loss_weights, groups = (tensor.to(device) for tensor in data)
    q = torch.tensor(QUERIES, dtype=torch.float32, device=device).expand(BATCH, -1, -1)
    isolated_groups = torch.arange(x.shape[1], device=device).expand(BATCH, -1)
    losses = []
    for step in range(STEPS):
        batch = torch.randint(len(x), (BATCH,), generator=rng).to(device)
        mass = isolated[batch] if arm == "ungrouped" else grouped[batch]
        sources = isolated_groups if arm == "ungrouped" else groups[batch]
        optimizer.zero_grad(set_to_none=True)
        weights = loss_weights[batch]
        if objective is None:
            logits = model(x[batch], y[batch], mass, sources, q)
            loss = (F.binary_cross_entropy_with_logits(logits, targets[batch], reduction="none") * weights).sum() / weights.sum()
        else:
            loss = objective(model, x[batch], y[batch], mass, sources, q, targets[batch], weights)
        loss.backward()
        optimizer.step()
        if step % 200 == 0 or step == STEPS - 1:
            losses.append(float(loss.detach()))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.write.parameters())
    parameters = sum(p.numel() for p in model.parameters())
    return model.to("cpu").eval().requires_grad_(False), {"loss": losses, "steps": STEPS, "parameters": parameters}


def probabilities(weights, support, queries):
    compatible = [(mask, weight) for mask, weight in enumerate(weights)
                  if all(bool(mask & (1 << (2 * row.descriptor[4] + row.descriptor[5]))) == bool(row.rejected)
                         for row in support if row.descriptor[-1])]
    total = sum(weight for _, weight in compatible)
    return [int(defect) * sum(weight for mask, weight in compatible if mask & (1 << cell)) / total
            for cell, defect in queries]


def forecast(models, histogram, support, world, split):
    kind, _, held, _, prior = world_policy(split, world, shifted=world >= 128)
    points = ((held, 1), (held ^ 3, 1), (held, 0))
    queries = [context(kind, cell, defect) for cell, defect in points]
    prediction = {}
    for name, model in models.items():
        model.restore(support, 1)
        prediction[name] = model.predict(queries)
    truth_prior = [0.] * 16
    for family, count in zip(FAMILIES, prior, strict=True):
        for m in family:
            truth_prior[m] = count / len(family)
    prediction["empirical"] = probabilities((histogram[kind] + .5).tolist(), support, points)
    prediction["oraclePrior"] = probabilities(truth_prior, support, points)
    return points, prediction


def collect(models, histogram, tools, split, count, *, correction_arm="grouped", augment_forecasts=None,
            tool_names=TOOLS):
    prepared = []
    for world in range(count):
        kind, mask, held, family, _ = world_policy(split, world, shifted=world >= 128)
        transport = ("openapi", "mcp")[world // len(TOOLS) % 2]
        call = tools[transport]
        support, observed = [], []
        for i, (cell, defect, group, provenance) in enumerate(layout(split, world, held)):
            value = take(call, split, world, cell, defect, i)
            assert value["rejected"] == int(bool(defect and mask & (1 << cell)))
            record = row_for(kind, i, cell, defect, group, provenance, value["rejected"])
            support.append(record)
            observed.append({"descriptor": record.descriptor, "source": group, "execution": value})
        points, prediction = forecast(models, histogram, support, world, split)
        row = {"world": world, "transport": transport, "tool": tool_names[kind], "family": family,
               "shifted": world >= 128, "support": observed, "points": points, "predictions": prediction}
        prepared.append((row, support))
    rows = [row for row, _ in prepared]
    if augment_forecasts is not None:
        augment_forecasts(rows)
    frozen = seal(rows)
    for row, support in prepared:
        world = row["world"]
        call = tools[row["transport"]]
        held = [take(call, split, world, cell, defect, 100 + index)
                for index, (cell, defect) in enumerate(row["points"])]
        row["heldReceipts"] = held
        row["labels"] = [item["rejected"] for item in held]
        kind, _, hidden, *_ = world_policy(split, world, shifted=row["shifted"])
        candidate = models[correction_arm]
        candidate.restore(support, 1)
        queries = [context(kind, *point) for point in row["points"]]
        saved = candidate.predict(queries)
        state = tuple(getattr(candidate, f"_state_{key}").clone() for key in State._fields)
        item = next(record for record in support if record.kind == "intervention")
        candidate.correct(replace(item, rejected=1 - item.rejected))
        changed = candidate.predict(queries) != saved
        replay = take(call, split, world, hidden ^ 3, 1, 200)
        assert replay["rejected"] == item.rejected
        candidate.correct(replace(item, rejected=replay["rejected"]))
        assert saved == row["predictions"][correction_arm] == candidate.predict(queries)
        assert all(torch.equal(value, getattr(candidate, f"_state_{key}")) for key, value in zip(State._fields, state, strict=True))
        row["correction"] = {"changed": changed, "execution": replay}
    assert frozen == seal([{key: value for key, value in row.items() if key not in {"labels", "correction", "heldReceipts"}} for row in rows])
    return rows, frozen


def summarize(rows, legacy):
    groups = {"all": rows, "shifted": [row for row in rows if row["shifted"]],
              "inFamily": [row for row in rows if not row["shifted"]]}
    groups.update({name: [r for r in rows if r["tool"] == name] for name in TOOLS})
    panels = {}
    for group, members in groups.items():
        panels[group] = {panel: {arm: score([row["predictions"][arm][i] for row in members],
                                           [row["labels"][i] for row in members]) for arm in members[0]["predictions"]}
                         for i, panel in enumerate(("unseen", "seenContext", "normal"))}
    unseen = panels["all"]["unseen"]
    difference = {arm: unseen[arm]["brier"] - unseen["grouped"]["brier"] for arm in unseen if arm != "grouped"}
    intervals = {}
    for arm in ("frozen", "ungrouped", "individual", "empirical"):
        errors = [score([r["predictions"][arm][0]], [r["labels"][0]])["brier"]
                  - score([r["predictions"]["grouped"][0]], [r["labels"][0]])["brier"] for r in rows]
        intervals[arm] = confidence_interval(errors)
    regressions = {name: panels["all"][name]["grouped"]["brier"] - panels["all"][name]["frozen"]["brier"]
                   for name in ("seenContext", "normal")}
    regressions.update({name: row["arms"]["grouped"]["brier"] - row["arms"]["frozen"]["brier"] for name, row in legacy.items()})
    keep = (difference["frozen"] >= .03 and difference["ungrouped"] >= .01 and difference["individual"] >= .01
            and difference["empirical"] >= -.005 and unseen["grouped"]["coverage"] >= .95
            and max(regressions["seenContext"], regressions["normal"]) <= .01
            and max(regressions["legacyDense"], regressions["legacySparse"]) <= .02)
    return {"panels": panels, "unseenGains": difference, "unseenIntervals": intervals, "regressions": regressions,
            "researchKeep": keep, "correctionsChanged": sum(row["correction"]["changed"] for row in rows)}


def audit(result, models, histogram, *, split=HOLD, run=RUN, arm="grouped", summarize_result=summarize):
    """Replay the frozen observations and verify each native receipt independently."""
    rows = result["rows"]
    assert result["run"] == run and [row["world"] for row in rows] == list(range(256))
    assert result["predictionSeal"] == seal([
        {key: value for key, value in row.items() if key not in {"labels", "correction", "heldReceipts"}} for row in rows
    ])
    calls = Counter()

    def replay(world, cell, defect, sequence, expected):
        actual = take(lambda value: resolve(split, **value), split, world, cell, defect, sequence)
        assert actual == expected
        calls[("openapi", "mcp")[world // len(TOOLS) % 2]] += 1
        return actual["rejected"]

    for row in rows:
        world = row["world"]
        kind, mask, hidden, family, _ = world_policy(split, world, shifted=world >= 128)
        assert row["tool"] == TOOLS[kind] and row["family"] == family and row["shifted"] == (world >= 128)
        support = []
        for i, ((cell, defect, group, provenance), entry) in enumerate(zip(layout(split, world, hidden), row["support"], strict=True)):
            rejected = replay(world, cell, defect, i, entry["execution"])
            assert rejected == int(bool(defect and mask & (1 << cell)))
            observation = row_for(kind, i, cell, defect, group, provenance, rejected)
            assert tuple(entry["descriptor"]) == observation.descriptor and entry["source"] == observation.group
            support.append(observation)
        points, prediction = forecast(models, histogram, support, world, split)
        assert list(points) == [tuple(point) for point in row["points"]] and prediction == row["predictions"]
        for i, ((cell, defect), label, receipt) in enumerate(zip(points, row["labels"], row["heldReceipts"], strict=True)):
            assert replay(world, cell, defect, 100 + i, receipt) == label
        model = models[arm]
        original = next(item for item in support if item.kind == "intervention")
        queries = [context(kind, *point) for point in points]
        model.correct(replace(original, rejected=1 - original.rejected))
        assert (model.predict(queries) != prediction[arm]) == row["correction"]["changed"]
        corrected = replay(world, hidden ^ 3, 1, 200, row["correction"]["execution"])
        assert corrected == original.rejected
        model.correct(replace(original, rejected=corrected))
        assert model.predict(queries) == prediction[arm]
    assert summarize_result(rows, result["legacy"]) == result["summary"]
    return {"verifiedWorlds": len(rows), "heldRequests": len(rows) * len(rows[0]["points"]), "auditedExecutions": calls}


def main():
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--train", action="store_true")
    stage.add_argument("--evaluate", action="store_true")
    stage.add_argument("--audit", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    log_path = args.weights_dir / "training.json"
    if args.train:
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        *data, histogram = training()
        runs = {}
        for arm in ARMS:
            start = monotonic()
            model, log = train(arm, data, args.device)
            path = args.weights_dir / f"{arm}.safetensors"
            save_file(model.state_dict(), path)
            runs[arm] = {**log, "seconds": monotonic() - start, "sha256": digest(path)}
        log = {"run": RUN, "release": args.release, "seed": SEED, "device": args.device, "histogram": histogram.tolist(), "runs": runs}
        log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")
        print(json.dumps(log, sort_keys=True))
        return
    frozen = Path(__file__).resolve().parents[1] / "models" / "rtm-persistent-sparse.safetensors"
    log = json.loads(log_path.read_text())
    models = {}
    for name in (*ARMS, "frozen"):
        path = args.weights_dir / f"{name}.safetensors" if name != "frozen" else frozen
        if name != "frozen":
            assert digest(path) == log["runs"][name]["sha256"]
        model = IndependentWriter() if name == "individual" else RelationMemory()
        model.load_state_dict(load_file(path), strict=True)
        models[name] = model.eval().requires_grad_(False)
    assert len({sum(p.numel() for p in m.parameters()) for m in models.values()}) == 1
    if args.audit:
        result = json.loads(args.audit.read_text())
        assert result["release"] == args.release and result["training"] == log and result["frozenWeights"] == digest(frozen)
        print(json.dumps(audit(result, models, torch.tensor(log["histogram"])), sort_keys=True))
        return
    with (http_tool(partial(resolve, HOLD), published=API, endpoint=ROUTE, structured=True) as http,
          mcp_tool(__file__, arguments=(HOLD,), structured=True) as mcp):
        rows, frozen_predictions = collect(models, torch.tensor(log["histogram"]), {"openapi": http, "mcp": mcp}, HOLD, 256)
    compared = {name: models[name] for name in ("grouped", "frozen")}
    legacy = {"legacyDense": legacy_evaluate(compared, f"{HOLD}/legacy-dense", 96, target=True),
              "legacySparse": legacy_evaluate(compared, f"{HOLD}/legacy-sparse", 96, target=True, select_support=sparse_support)}
    result = {"run": RUN, "release": args.release, "training": log, "frozenWeights": digest(frozen),
              "predictionSeal": frozen_predictions, "legacy": legacy, "summary": summarize(rows, legacy), "rows": rows}
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, sys.argv[2]), name="Actual validation tools", structured=True, payload_model=Probe)
    else:
        main()
