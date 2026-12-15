"""Learn a joint diagnostic distribution from actual initial contrasts."""

import argparse
from collections import Counter, defaultdict
from functools import cache, partial
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from pydantic import Field
from safetensors.torch import load_file, save_file
import torch
from torch.nn.functional import cross_entropy

import rtm_grouped_memory_training as grouped
import rtm_rolling_contrast_probes as history
import rtm_signed_route_transfer as signed
import rtm_third_field_acquisition as third

RUN = 557
NAMESPACE = "rtm/557/contrast-routed-inspection"
SEED, STEPS, DEVELOPMENT, PER_PANEL = 55701, 600, 4096, 256
PANELS = ("familiar", "drift", "uninformative")
RELIABILITY = (.875, .625, .5)
READERS = ("relation", "individual", "raw", "contrast", "oracle")
ARMS = (*READERS, "fixed", "contrastAtRelation", "relationAtContrast")
PROFILES = (3, 4, 5, 6)
take = partial(third.take, namespace=NAMESPACE)


class Probe(third.Probe):
    episode: int = Field(ge=0, lt=len(PANELS) * PER_PANEL)


API = {
    **third.API,
    "info": {"title": "Native validation with competing diagnostic profiles", "version": "1"},
    "paths": {third.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
        "schema": Probe.model_json_schema(),
    }}}}}},
}


def contrasts(values):
    baseline, left, right = values
    return baseline ^ left, baseline ^ right


@cache
def law(values, reliability, informative=True):
    left, right = contrasts(values)
    route_zero = .5 if left == right else reliability if left > right else 1 - reliability
    weights = [0.] * 16
    for route, target in product((0, 1), repeat=2):
        entry = (.5 if not informative else .9375)
        accuracy = [entry if route == probe else .5 for probe in (0, 1)] + [.9375, .875]
        for mask in range(16):
            probability = .5 * (route_zero if route == 0 else 1 - route_zero)
            for position, match in enumerate(accuracy):
                probability *= match if third.bit(mask, position) == target else 1 - match
            weights[mask] += probability
    return tuple(weights)


@cache
def case(split, index, *, namespace=NAMESPACE):
    rng = Random(f"{namespace}/{split}/{index}")
    values = (rng.randrange(2), rng.randrange(2), rng.randrange(2))
    if split == "development":
        schedule = (.875, .875, .75, .5)
        accuracy, linked = schedule[index % 4], index % 4 != 3
    else:
        panel = index // PER_PANEL
        accuracy, linked = RELIABILITY[panel], panel != 2
    target = rng.choices(range(16), weights=law(values, accuracy, linked), k=1)[0]
    kind = (index // 4) % len(signed.TOOLS)
    return kind, values, target


def provider(*, episode, first_option, second_option, malformed, sequence, compatibility_option=False,
             namespace=NAMESPACE):
    point = 4 * compatibility_option + 2 * first_option + second_option
    assert point < 7
    kind, values, mask = case("held", episode, namespace=namespace)
    reject = values[point] if point < 3 else third.bit(mask, PROFILES.index(point))
    outcome = signed.native(kind, bool(malformed and reject), episode * 256 + sequence)
    receipt = sha256(f"{namespace}/{episode}/{point}/{int(malformed)}/{sequence}/{outcome}".encode()).hexdigest()
    return {"rejected": outcome, "receipt": receipt}


def records(kind, initial):
    return history.encode_history(kind, [[(0, initial[0]), (point, initial[point])] for point in (1, 2)])


def training_examples():
    features, labels = [], []
    for index in range(DEVELOPMENT):
        kind, initial, mask = case("development", index)
        features.append(records(kind, initial))
        labels.append(mask)
    return tuple(torch.tensor(rows, dtype=torch.float32) for rows in zip(*features, strict=True)), torch.tensor(labels)


def fit(directory, device, release):
    directory.mkdir(parents=True, exist_ok=True)
    arrays, labels = training_examples()
    descriptors, results, labels = (*(array.to(device) for array in arrays), labels.to(device))
    metadata = {"run": RUN, "release": release, "seed": SEED, "steps": STEPS, "examples": DEVELOPMENT, "models": {}}
    for name in READERS[:2]:
        torch.manual_seed(SEED)
        minibatches = torch.Generator().manual_seed(SEED)
        model = history.HistoryMemory(name == "relation").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        losses = []
        for iteration in range(STEPS):
            selection = torch.randint(DEVELOPMENT, (64,), generator=minibatches).to(device)
            loss = cross_entropy(model(descriptors[selection], results[selection]), labels[selection])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if iteration % 100 == 99:
                losses.append(float(loss.detach()))
        target = directory / f"{name}.safetensors"
        save_file({key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}, target)
        metadata["models"][name] = {"sha256": sha256(target.read_bytes()).hexdigest(), "lossEvery100": losses,
                                    "parameters": sum(parameter.numel() for parameter in model.parameters())}
    assert metadata["models"]["relation"]["parameters"] == metadata["models"]["individual"]["parameters"]
    (directory / "training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def swapped(mask):
    return (mask & 12) | (third.bit(mask, 0) << 1) | third.bit(mask, 1)


def fitted_direct():
    raw, invariant = defaultdict(Counter), defaultdict(Counter)
    for index in range(DEVELOPMENT):
        _, values, mask = case("development", index)
        raw[values][mask] += 1
        left, right = contrasts(values)
        invariant[left, right][mask] += .5
        invariant[right, left][swapped(mask)] += .5
    return tuple({key: third.distribution([counter[mask] + .5 for mask in range(16)])
                  for key, counter in fitted.items()} for fitted in (raw, invariant))


def conditional(prior, action, value):
    return third.distribution(tuple(weight if third.bit(mask, action) == value else 0.
                                    for mask, weight in enumerate(prior)))


def marginal(prior, point):
    return sum(weight for mask, weight in enumerate(prior) if third.bit(mask, point))


def forecasts(prior):
    return tuple(marginal(prior, point) for point in (2, 3)) if prior else (.5, .5)


def risk(truth, candidate, action):
    probability = marginal(truth, action)
    residual = 0.
    for value, mass in enumerate((1 - probability, probability)):
        if not mass:
            continue
        exact = forecasts(conditional(truth, action, value))
        predicted = forecasts(conditional(candidate, action, value))
        residual += mass * mean(p * (1 - p) + (p - q) ** 2 for p, q in zip(exact, predicted, strict=True))
    return residual


def choose(prior):
    return min((0, 1), key=lambda index: (round(risk(prior, prior, index), 10), index))


def preflight():
    result = {}
    for panel, name in enumerate(PANELS):
        priors = [law(values, RELIABILITY[panel], panel != 2) for values in product((0, 1), repeat=3)]
        adaptive = [choose(prior) for prior in priors]
        fixed = [mean(risk(prior, prior, position) for prior in priors) for position in (0, 1)]
        expected = mean(risk(prior, prior, action) for prior, action in zip(priors, adaptive, strict=True))
        result[name] = {"adaptiveBrier": expected, "fixedBrier": fixed, "gainOverBestFixed": min(fixed) - expected,
                        "selectionShare": [adaptive.count(action) / len(priors) for action in (0, 1)]}
    assert min(result["familiar"]["selectionShare"]) >= .15 and result["familiar"]["gainOverBestFixed"] >= .01
    return result


@torch.no_grad()
def candidate_beliefs(models, raw, invariant, kind, values):
    descriptors, outcomes = (torch.tensor([items], dtype=torch.float32) for items in records(kind, values))
    beliefs = {name: tuple(model(descriptors, outcomes).double().softmax(-1)[0].tolist()) for name, model in models.items()}
    beliefs.update(raw=raw[values], contrast=invariant[contrasts(values)])
    return beliefs


def decide(models, raw, invariant, kind, panel, values):
    beliefs = candidate_beliefs(models, raw, invariant, kind, values)
    beliefs["oracle"] = law(values, RELIABILITY[panel], panel != 2)
    plans = {name: choose(prior) for name, prior in beliefs.items()}
    plans.update(fixed=0, contrastAtRelation=plans["relation"], relationAtContrast=plans["contrast"])
    return beliefs, plans


def reader(arm):
    return {"fixed": "contrast", "contrastAtRelation": "contrast", "relationAtContrast": "relation"}.get(arm, arm)


def summarize(rows):
    cohorts = {"all": rows}
    cohorts.update({name: rows[index * PER_PANEL:(index + 1) * PER_PANEL] for index, name in enumerate(PANELS)})
    report = {}
    for label, cohort in cohorts.items():
        losses = {arm: [mean((probability - result["rejected"]) ** 2 for probability, result in
                            zip(row["forecasts"][arm], row["outcomes"], strict=True))
                        for row in cohort] for arm in ARMS}
        comparisons = {}
        for arm in ("individual", "raw", "contrast", "contrastAtRelation", "relationAtContrast", "fixed"):
            delta = [base - candidate for base, candidate in zip(losses[arm], losses["relation"], strict=True)]
            comparisons[arm] = {"gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[label] = {"brier": {arm: mean(scores) for arm, scores in losses.items()},
                         "expectedBrier": {arm: mean(row["expected"][arm] for row in cohort) for arm in ARMS},
                         "newFieldSelections": {arm: sum(row["plans"][arm] == 1 for row in cohort) for arm in ARMS},
                         "relationOver": comparisons}
    return report


def load_models(directory):
    metadata = json.loads((directory / "training.json").read_text())
    models = {}
    for name, details in metadata["models"].items():
        path = directory / f"{name}.safetensors"
        assert sha256(path.read_bytes()).hexdigest() == details["sha256"]
        model = history.HistoryMemory(name == "relation").eval()
        model.load_state_dict(load_file(path))
        models[name] = model
    return models, metadata


def evaluate(models, metadata, calls, release):
    bound = preflight()
    raw, invariant = fitted_direct()
    rows, memories = [], []
    for episode in range(len(PANELS) * PER_PANEL):
        kind = (episode // 4) % len(signed.TOOLS)
        panel = episode // PER_PANEL
        transport = ("openapi", "mcp")[(episode // 16) % 2]
        call = calls[transport]
        initial = [take(call, episode, point, True, point) for point in range(3)]
        values = tuple(packet["rejected"] for packet in initial)
        beliefs, plans = decide(models, raw, invariant, kind, panel, values)
        expected = {arm: risk(beliefs["oracle"], beliefs[reader(arm)], action) for arm, action in plans.items()}
        rows.append({"episode": episode, "tool": signed.TOOLS[kind], "transport": transport,
                     "initial": initial, "plans": plans, "expected": expected})
        memories.append(beliefs)
    plan_seal = grouped.seal(rows)
    for row, beliefs in zip(rows, memories, strict=True):
        episode, call = row["episode"], calls[row["transport"]]
        actual = {action: take(call, episode, PROFILES[action], True, 10 + action)
                  for action in sorted(set(row["plans"].values()))}
        row["interventions"] = list(actual.values())
        row["forecasts"] = {arm: forecasts(conditional(beliefs[reader(arm)], action, actual[action]["rejected"]))
                            for arm, action in row["plans"].items()}
    forecast_seal = grouped.seal(rows)
    for row in rows:
        episode, call = row["episode"], calls[row["transport"]]
        row["outcomes"] = [take(call, episode, point, True, 20 + point) for point in PROFILES[2:]]
        assert [item["rejected"] for item in row["outcomes"]] == [third.bit(case("held", episode)[2], point)
                                                                 for point in (2, 3)]
    assert plan_seal == grouped.seal([{k: v for k, v in row.items() if k not in
                                      ("interventions", "forecasts", "outcomes")} for row in rows])
    assert forecast_seal == grouped.seal([{k: v for k, v in row.items() if k != "outcomes"} for row in rows])
    corrections = []
    for row, before in zip(rows[::12], memories[::12], strict=True):
        episode, call = row["episode"], calls[row["transport"]]
        panel, kind = episode // PER_PANEL, signed.TOOLS.index(row["tool"])
        initial = tuple(packet["rejected"] for packet in row["initial"])
        wrong, wrong_plans = decide(models, raw, invariant, kind, panel, (*initial[:2], initial[2] ^ 1))
        actual = take(call, episode, 2, True, 72)
        after, plan = decide(models, raw, invariant, kind, panel, (*initial[:2], actual["rejected"]))
        assert after == before and wrong["relation"] != after["relation"] and plan == row["plans"]
        recorded = {PROFILES.index(item["point"]): item["rejected"] for item in row["interventions"]}
        replayed = {arm: forecasts(conditional(after[reader(arm)], action, recorded[action])) for arm, action in plan.items()}
        assert replayed == row["forecasts"]
        corrections.append({"episode": episode, "execution": actual, "relationPlanChanged": wrong_plans["relation"] != plan["relation"]})
    return {"run": RUN, "release": release, "training": metadata, "bound": bound, "planSeal": plan_seal,
            "forecastSeal": forecast_seal, "summary": summarize(rows), "rows": rows, "corrections": corrections}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "preflight", "evaluate", "stdio"):
        mode.add_argument(f"--{name}", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(provider, name="Validation through alternative profiles", structured=True, payload_model=Probe)
        return
    if args.preflight:
        print(json.dumps(preflight(), indent=2, sort_keys=True))
        return
    if args.train:
        fit(args.weights, args.device, args.release)
        return
    models, metadata = load_models(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(models, metadata, dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req)),
                          original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"verified": len(result["rows"]), "planSeal": result["planSeal"],
                          "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with (grouped.http_tool(provider, published=API, endpoint=third.ROUTE, structured=True) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(models, metadata, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
