"""Train and evaluate active six-field relations with native held policy outcomes."""

import argparse
from collections import Counter
from contextlib import closing
from functools import cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
import sys

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_multi_field_memory import FIELDS, MultiFieldMemory, load_models, point_table, policies, save_model
import rtm_signed_route_transfer as signed

RUN = 570
NAMESPACE = "rtm/570/native-six-field"
FIELD_NAMESPACE = "rtm/571/field-addressed-six-field"
CONNECTED_NAMESPACE = "rtm/574/connected-six-field"
VALUE_NAMESPACE = "rtm/575/learned-intervention-value"
SEED, UPDATES, TRAIN, PANEL = 57001, 800, 4096, 128
INITIAL = tuple(range(4))
PROBES = tuple(origin | (1 << index) for origin in INITIAL for index in range(2, FIELDS))
QUESTIONS = tuple(point for point in range(1 << FIELDS) if (point >> 2).bit_count() >= 2)
NAMES = ("modern_mode", "verify_order", "legacy_input", "extra_fields", "strict_layout", "fallback_allowed")
PANELS = ("familiar", "compositionShift")
TOOLS = ("sqlite-constraint", *signed.TOOLS[1:])
METHODS = ("relation", "individual", "direct", "fixed", "oracle")
CROSS = {"directAtRelation": ("direct", "relation"), "relationAtDirect": ("relation", "direct")}
FIELD_CROSS = {"relationAtField": ("relation", "field"), "fieldAtRelation": ("field", "relation"),
               "directAtField": ("direct", "field"), "fieldAtDirect": ("field", "direct")}
CONNECTED_CROSS = {"directAtConnected": ("direct", "connected"), "connectedAtDirect": ("connected", "direct")}
WEIGHTS = ((2, 4, 4, 3, 3), (1, 2, 2, 6, 5))
FAMILIES = policies()
FLAT = tuple(rule for family in FAMILIES for rule in family)
TRUTH = np.array([[rule.outcome(point) for point in range(1 << FIELDS)] for rule in FLAT], dtype=np.float64)
POINTS = torch.tensor(point_table(), dtype=torch.float32)
ROUTE = "/v5/native-validate"


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=2 * PANEL)
    modern_mode: bool
    verify_order: bool
    legacy_input: bool = False
    extra_fields: bool = False
    strict_layout: bool = False
    fallback_allowed: bool = False
    sequence: int = Field(ge=0, lt=256)


API = {"openapi": "3.1.0", "info": {"title": "Six registered validation options", "version": "1"},
       "paths": {ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Probe.model_json_schema(),
       }}}}}}}


def distribution(counts):
    weights = [count / len(family) for count, family in zip(counts, FAMILIES, strict=True) for _ in family]
    return np.array(weights, dtype=np.float64) / sum(counts)


@cache
def case(split, episode, *, namespace=NAMESPACE):
    rng = Random(f"{namespace}/{split}/{episode}")
    weights = WEIGHTS[1 if split == "held" and episode >= PANEL else 0]
    family = rng.choices(range(len(FAMILIES)), weights=weights, k=1)[0]
    rule = rng.choice(FAMILIES[family])
    queries = tuple(rng.sample(QUESTIONS, 10))
    sampled = tuple(rng.sample(PROBES, 7))
    return family, rule, queries, sampled


def native(kind, rule, point, marker):
    if kind:
        return signed.native(kind, bool(rule.outcome(point)), marker)
    options = tuple((point >> index) & 1 for index in range(FIELDS))
    fields = ",".join(f"x{i} INTEGER" for i in range(FIELDS))
    with closing(sqlite3.connect(":memory:")) as database:
        database.execute(f"CREATE TABLE sample({fields}, CHECK({rule.sqlite_condition()}))")
        try:
            database.execute("INSERT INTO sample VALUES(?,?,?,?,?,?)", options)
        except sqlite3.IntegrityError:
            return 1
    return 0


def provider(*, episode, sequence, namespace=NAMESPACE, **options):
    point = sum(int(options.get(field, False)) << index for index, field in enumerate(NAMES))
    _, rule, _, _ = case("held", episode, namespace=namespace)
    outcome = native(episode % len(TOOLS), rule, point, episode * 256 + sequence)
    receipt = sha256(f"{namespace}/{episode}/{point}/{sequence}/{outcome}".encode()).hexdigest()
    return {"rejected": outcome, "receipt": receipt}


def take(call, episode, point, sequence, *, namespace=NAMESPACE):
    request = {"episode": episode, "sequence": sequence}
    for index, name in enumerate(NAMES):
        value = bool((point >> index) & 1)
        if index < 2 or value:
            request[name] = value
    output = call(request)
    outcome = output["rejected"]
    assert output.keys() == {"rejected", "receipt"} and type(outcome) is int and outcome in (0, 1)
    assert output["receipt"] == sha256(f"{namespace}/{episode}/{point}/{sequence}/{outcome}".encode()).hexdigest()
    return {"point": point, "request": request, **output}


def training_arrays():
    inputs, known, choices, target = [], [], [], []
    counts = Counter()
    for episode in range(TRAIN):
        family, rule, queries, sampled = case("training", episode)
        counts[family] += 1
        support = (*INITIAL, *sampled[:3])
        probes = (*queries, *sampled[3:])
        inputs.append(list(support))
        known.append([rule.outcome(point) for point in support])
        choices.append(list(probes))
        target.append([rule.outcome(point) for point in probes])
    return inputs, known, choices, target, counts


def train(directory, device, release, *, fieldwise=False):
    directory.mkdir(parents=True, exist_ok=True)
    inputs, known, choices, target, counts = training_arrays()
    x, q = POINTS[torch.tensor(inputs)].to(device), POINTS[torch.tensor(choices)].to(device)
    y, labels = (torch.tensor(value, dtype=torch.float32, device=device) for value in (known, target))
    report = {"run": 571 if fieldwise else RUN, "release": release, "seed": SEED, "updates": UPDATES, "examples": TRAIN,
              "familyCounts": [counts[k] for k in range(len(FAMILIES))], "models": {}}
    model_names = (*METHODS[:2], "field") if fieldwise else METHODS[:2]
    for method in model_names:
        torch.manual_seed(SEED)
        samples = torch.Generator().manual_seed(SEED)
        model = MultiFieldMemory(method != "individual", field_addressed=method == "field").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        trace = []
        for step in range(UPDATES):
            selected = torch.randint(TRAIN, (32,), generator=samples).to(device)
            size = 4 + step % 4
            loss = binary_cross_entropy_with_logits(model(x[selected, :size], y[selected, :size], q[selected]),
                                                    labels[selected])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 100 == 99:
                trace.append(float(loss.detach()))
        artifact = save_model(model, directory, method)
        report["models"][method] = {"parameters": sum(value.numel() for value in model.parameters()),
                                    "sha256": sha256(artifact.read_bytes()).hexdigest(), "lossEvery100": trace}
    assert len({entry["parameters"] for entry in report["models"].values()}) == 1
    (directory / "training.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def evidence(rows):
    return tuple((row["point"], row["rejected"]) for row in rows)


def allowed(prior, support):
    weights = prior.copy()
    for point, outcome in support:
        weights[TRUTH[:, point] != outcome] = 0.
    total = weights.sum()
    assert total > 0.
    return weights / total


def direct_predict(posterior, target):
    return tuple(float(x) for x in posterior @ TRUTH[:, target])


def direct_plan(prior, support, actions, queries):
    weights = allowed(prior, support)
    scores = {}
    conditional = TRUTH[:, queries]
    for action in actions:
        residual = 0.
        for observed in (0, 1):
            branch = np.where(TRUTH[:, action] == observed, weights, 0.)
            mass = branch.sum()
            if mass:
                p = branch @ conditional / mass
                residual += mass * float(np.mean(p * (1 - p)))
        scores[action] = residual
    return min(actions, key=lambda action: (round(scores[action], 10), action))


def tensor_rows(support):
    return POINTS[[point for point, _ in support]], torch.tensor([label for _, label in support], dtype=torch.float32)


@torch.no_grad()
def neural_predict(model, support, target):
    points, outcomes = tensor_rows(support)
    return tuple(float(value) for value in model(points[None], outcomes[None], POINTS[list(target)][None])[0].sigmoid())


@torch.no_grad()
def verify_fields(model, support, queries, known):
    permutation = [2, 0, 5, 4, 1, 3]
    complements = torch.tensor([1, 0, 1, 0, 0, 1])
    points, labels = tensor_rows(support)
    x = (points[:, permutation].long() ^ complements).float()
    q = (POINTS[list(queries)][:, permutation].long() ^ complements).float()
    renamed = model(x[None], labels[None], q[None])[0].sigmoid().tolist()
    delta = max(abs(a - b) for a, b in zip(renamed, known, strict=True))
    assert delta <= 1e-6
    return delta


@torch.no_grad()
def learned_plan(model, support, actions, queries, *, tolerance=0.):
    points, outcomes = tensor_rows(support)
    before = model(points[None], outcomes[None], POINTS[list(actions) + list(queries)][None])[0].sigmoid().double()
    replicated = len(actions) * 2
    added = POINTS[list(actions)].repeat_interleave(2, dim=0)
    x = torch.cat((points.expand(replicated, -1, -1), added.unsqueeze(1)), dim=1)
    y = torch.cat((outcomes.expand(replicated, -1), torch.tensor((0., 1.) * len(actions)).unsqueeze(1)), dim=1)
    predicted = model(x, y, POINTS[list(queries)].expand(replicated, -1, -1)).sigmoid().double()
    lower, upper = predicted[::2], predicted[1::2]
    p = before[:len(actions), None]
    expected = p * upper * (1 - upper) + (1 - p) * lower * (1 - lower)
    inconsistency = (p * upper + (1 - p) * lower - before[len(actions):]).square()
    scores = (expected + inconsistency).mean(-1).tolist()
    if tolerance:
        threshold = min(scores) + tolerance
        return min(action for action, score in zip(actions, scores, strict=True) if score <= threshold)
    return min(zip(actions, scores, strict=True), key=lambda item: (round(item[1], 7), item[0]))[0]


def score(rows, methods, crossover):
    report = {}
    reference = "relation" if "relation" in methods else "connected"
    for name in ("all", *PANELS):
        cohort = [row for row in rows if name in ("all", row["panel"])]
        losses = {arm: [mean((value - label["rejected"]) ** 2 for value, label in
                            zip(row["probabilities"][arm], row["outcomes"], strict=True))
                        for row in cohort] for arm in (*methods, *crossover)}
        gains = {}
        for arm, values in losses.items():
            if arm == reference:
                continue
            delta = [p - q for p, q in zip(values, losses[reference], strict=True)]
            gains[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        found = {arm: sum(len(row["discoveries"][arm]) for row in cohort) for arm in methods}
        report[name] = {"policies": len(cohort), "brier": {arm: mean(values) for arm, values in losses.items()},
                        f"{reference}Over": gains, "hiddenFields": sum(len(row["hiddenActiveFields"]) for row in cohort),
                        "witnessedHiddenFields": found}
        specialist = next((name for name in ("learnedPlan", "field", "connected") if name in methods), None)
        if specialist:
            gains = {}
            for arm, values in losses.items():
                if arm == specialist:
                    continue
                delta = [p - q for p, q in zip(values, losses[specialist], strict=True)]
                gains[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
            report[name][f"{specialist}Over"] = gains
    return report


def active_fields(rule):
    return sorted(index for index in range(2, FIELDS) if any(
        rule.outcome(point) != rule.outcome(point ^ (1 << index)) for point in range(1 << FIELDS)))


def witnessed(support, initial):
    return sorted({(point >> 2).bit_length() + 1 for point, value in support[4:]
                   if value != initial[point & 3][1]})


def evaluate(models, metadata, calls, release, *, fieldwise=False, connected=False, planner=None):
    namespace = FIELD_NAMESPACE if fieldwise else NAMESPACE
    collect = partial(take, namespace=namespace)
    methods = (*METHODS, "field") if fieldwise else METHODS
    crossover = {**CROSS, **FIELD_CROSS} if fieldwise else CROSS
    if connected:
        namespace = CONNECTED_NAMESPACE
        collect = partial(take, namespace=namespace)
        methods = ("relation", "connected", "connectedIndividual", "direct", "fixed", "oracle")
        crossover = {**CROSS, **CONNECTED_CROSS}
    if planner is not None:
        namespace = VALUE_NAMESPACE
        collect = partial(take, namespace=namespace)
        methods = ("connected", "learnedPlan", "direct", "fixed", "oracle")
        crossover = {"directAtLearned": ("direct", "learnedPlan"), "connectedAtDirect": ("connected", "direct")}
    readings = {**{method: (method, method) for method in methods}, **crossover}
    if planner is not None:
        readings["learnedPlan"] = ("connected", "learnedPlan")
    prior = distribution([count + .5 for count in metadata["familyCounts"]])
    oracle = [distribution(counts) for counts in WEIGHTS]
    rows = []
    for episode in range(PANEL * len(PANELS)):
        panel = episode // PANEL
        transport = ("openapi", "mcp")[(episode // len(TOOLS)) % 2]
        call = calls[transport]
        _, rule, queries, _ = case("held", episode, namespace=namespace)
        initial = [collect(call, episode, point, point) for point in INITIAL]
        supports = {arm: list(initial) for arm in methods}
        stages = []
        for step in range(3):
            plans = {}
            for arm, records in supports.items():
                observed = evidence(records)
                pending = tuple(point for point in PROBES if point not in {key for key, _ in observed})
                if arm == "learnedPlan":
                    plans[arm] = planner.choose(observed, pending, queries)
                elif arm in models:
                    plans[arm] = learned_plan(models[arm], observed, pending, queries,
                                              tolerance=1e-6 if fieldwise or connected else 0.)
                elif arm == "fixed":
                    plans[arm] = pending[0]
                else:
                    plans[arm] = direct_plan(oracle[panel] if arm == "oracle" else prior, observed, pending, queries)
            checkpoint = grouped.seal({"plan": plans, "prefix": {k: evidence(v) for k, v in supports.items()}})
            receipts = {point: collect(call, episode, point, 20 + step) for point in sorted(set(plans.values()))}
            for arm, point in plans.items():
                supports[arm].append(receipts[point])
            stages.append({"steps": plans, "planSeal": checkpoint, "executions": list(receipts.values())})
        predictions = {}
        for name, (reader, source_arm) in readings.items():
            observed = evidence(supports[source_arm])
            predictions[name] = (neural_predict(models[reader], observed, queries) if reader in models else
                                 direct_predict(allowed(oracle[panel] if reader == "oracle" else prior, observed), queries))
        discoveries = {arm: witnessed(evidence(records), evidence(initial)) for arm, records in supports.items()}
        active = active_fields(rule)
        assert all(set(fields) <= set(active) for fields in discoveries.values())
        row = {"episode": episode, "panel": PANELS[panel], "tool": TOOLS[episode % len(TOOLS)], "transport": transport,
               "queries": queries, "initial": initial, "stages": stages, "probabilities": predictions,
               "hiddenActiveFields": active, "discoveries": discoveries}
        if episode % 8 == 0:
            pairs = (("relation", "correction"), ("field", "fieldCorrection")) if fieldwise else (("relation", "correction"),)
            if connected:
                pairs = (*pairs, ("connected", "connectedCorrection"))
            if planner is not None:
                pairs = (("connected", "connectedCorrection"), ("learnedPlan", "planCorrection"))
            for index, (arm, key) in enumerate(pairs):
                observed = supports[arm]
                entry = observed[-1]
                wrong = [*observed[:-1], dict(entry, rejected=entry["rejected"] ^ 1)]
                model = models[readings[arm][0]]
                alternate = neural_predict(model, evidence(wrong), queries)
                corrected = collect(call, episode, entry["point"], 88 + index)
                replay = neural_predict(model, evidence([*observed[:-1], corrected]), queries)
                assert replay == predictions[arm] and alternate != replay
                row[key] = corrected
            if fieldwise:
                row["fieldRenameDelta"] = verify_fields(models["field"], evidence(supports["field"]), queries,
                                                        predictions["field"])
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        call, episode = calls[row["transport"]], row["episode"]
        row["outcomes"] = [collect(call, episode, point, 100 + index) for index, point in enumerate(row["queries"])]
        assert [label["rejected"] for label in row["outcomes"]] == [
            case("held", episode, namespace=namespace)[1].outcome(point) for point in row["queries"]
        ]
    assert seal == grouped.seal([{key: value for key, value in row.items() if key != "outcomes"} for row in rows])
    run = 575 if planner is not None else 574 if connected else 571 if fieldwise else RUN
    return {"run": run, "release": release, "training": metadata, "forecastSeal": seal,
            "summary": score(rows, methods, crossover), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "evaluate", "stdio"):
        mode.add_argument(f"--{name}", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fieldwise", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    resolve = partial(provider, namespace=FIELD_NAMESPACE if args.fieldwise else NAMESPACE)
    if args.stdio:
        grouped.stdio(resolve, name="Six field native validation", structured=True, payload_model=Probe)
        return
    if args.train:
        train(args.weights, args.device, args.release, fieldwise=args.fieldwise)
        return
    meta = json.loads((args.weights / "training.json").read_text())
    for name, entry in meta["models"].items():
        assert sha256((args.weights / f"{name}.safetensors").read_bytes()).hexdigest() == entry["sha256"]
    models = load_models(args.weights, tuple(meta["models"]))
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(models, meta, dict.fromkeys(("openapi", "mcp"), lambda req: resolve(**req)),
                          original["release"], fieldwise=args.fieldwise)
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    arguments = ("--fieldwise",) if args.fieldwise else ()
    with (persistent_http_tool(publication=API, provider=resolve, endpoint=ROUTE) as http,
          grouped.mcp_tool(__file__, arguments=arguments, structured=True) as mcp):
        result = evaluate(models, meta, {"openapi": http, "mcp": mcp}, args.release, fieldwise=args.fieldwise)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
