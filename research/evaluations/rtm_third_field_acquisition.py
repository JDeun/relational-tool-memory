"""Test a frozen relationship reader's choice of one real intervention on a new field."""

import argparse
from collections import Counter
from functools import cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from pydantic import BaseModel, ConfigDict, Field
import torch

import rtm_axis_prior_shift as regimes
import rtm_grouped_memory_training as grouped
import rtm_signed_route_transfer as signed
from rtm_model.axis_memory import AxisMemory
from rtm_model.schema_relation import supported_relation

RUN = 555
NAMESPACE = "rtm/555/third-field"
PER_PANEL = 256
DEVELOPMENT = 2048
PANEL_WEIGHTS = ((.55, .25, .15, .05), (.20, .55, .15, .10))
ACTIONS = (3, 4)
QUERIES = (5, 6, 7)
READERS = ("empirical", "structured", "axis", "oracle")
ARMS = (*READERS, "structuredAtAxis", "axisAtStructured", "alwaysNew")
ROUTE = "/v4/validate"


class Probe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=2 * PER_PANEL)
    first_option: bool
    second_option: bool
    compatibility_option: bool = False
    malformed: bool
    sequence: int = Field(ge=0, lt=256)


API = {
    "openapi": "3.1.0",
    "info": {"title": "Validation across three approved options", "version": "1"},
    "paths": {ROUTE: {"post": {"requestBody": {"content": {"application/json": {
        "schema": Probe.model_json_schema(),
    }}}}}},
}


def bit(mask, point):
    return (mask >> point) & 1


def distribution(weights):
    total = sum(weights)
    return tuple(weight / total for weight in weights) if total else ()


def transition(base, changed, redraw):
    return (int(base == changed), .25 if (base ^ changed).bit_count() == 1 else 0.,
            int(base ^ changed == 15), redraw[changed])


def joint(visible, proportions):
    return tuple(visible[mask & 15] * sum(weight * p for weight, p in zip(
        proportions, transition(mask & 15, mask >> 4, visible), strict=True))
        for mask in range(256))


@cache
def known_prior(panel):
    return joint(regimes.regime_prior(bool(panel)), PANEL_WEIGHTS[panel])


def sample_prior(prior, split, episode):
    rng = Random(f"{NAMESPACE}/{split}/{episode}")
    return rng.choices(range(256), weights=prior, k=1)[0]


@cache
def world(episode):
    panel, site = divmod(episode, PER_PANEL)
    return site % len(signed.TOOLS), sample_prior(known_prior(panel), "held", episode)


def development_priors():
    counts = Counter(sample_prior(known_prior(0), "development", i) for i in range(DEVELOPMENT))
    visible = distribution([.5 + sum(counts[(changed << 4) | base] for changed in range(16))
                            for base in range(16)])
    proportions = (.25,) * 4
    likelihoods = [(count, transition(mask & 15, mask >> 4, visible)) for mask, count in sorted(counts.items())]
    for _ in range(32):
        masses = [.5] * 4
        for count, choices in likelihoods:
            posterior = distribution(tuple(weight * p for weight, p in zip(proportions, choices, strict=True)))
            for index, value in enumerate(posterior):
                masses[index] += count * value
        proportions = distribution(masses)
    return distribution([counts[mask] + .5 for mask in range(256)]), joint(visible, proportions), proportions


def provider(*, episode, first_option, second_option, malformed, sequence, compatibility_option=False):
    point = 4 * compatibility_option + 2 * first_option + second_option
    kind, mask = world(episode)
    rejected = signed.native(kind, bool(malformed and bit(mask, point)), episode * 256 + sequence)
    receipt = sha256(f"{NAMESPACE}/{episode}/{point}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": receipt}


def take(call, episode, point, malformed, sequence, *, namespace=NAMESPACE):
    request = {"episode": episode, "first_option": bool(bit(point, 1)), "second_option": bool(bit(point, 0)),
               "malformed": bool(malformed), "sequence": sequence}
    if bit(point, 2):
        request["compatibility_option"] = True
    response = call(request)
    rejected = response["rejected"]
    assert set(response) == {"rejected", "receipt"} and type(rejected) is int and rejected in (0, 1)
    assert response["receipt"] == sha256(
        f"{namespace}/{episode}/{point}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"request": request, "point": point, **response}


def condition(prior, evidence):
    return distribution(tuple(weight if all(bit(mask, point) == value for point, value in evidence) else 0.
                              for mask, weight in enumerate(prior)))


def marginal(prior, point):
    return sum(weight for mask, weight in enumerate(prior) if bit(mask, point))


def outcomes(prior, action):
    for value in (0, 1):
        conditional = condition(prior, ((action, value),))
        yield conditional


def predict(prior):
    return tuple(marginal(prior, point) for point in QUERIES) if prior else (.5,) * len(QUERIES)


def risk(truth, forecast, action):
    action_mass = marginal(truth, action)
    return sum(mass * mean(p * (1 - p) + (q - p) ** 2 for p, q in zip(
        predict(exact), predict(candidate), strict=True))
        for mass, exact, candidate in zip((1 - action_mass, action_mass), outcomes(truth, action),
                                          outcomes(forecast, action), strict=True) if mass > 0)


def choose(prior):
    risks = {action: risk(prior, prior, action) for action in ACTIONS}
    return min(ACTIONS, key=lambda action: (round(risks[action], 12), action))


def axis_posterior(memory, kind, captures, direct):
    rows = []
    for index, receipt in enumerate(captures):
        request = receipt["request"]
        intervention = request["malformed"] and receipt["point"] in (1, 2)
        rows.append(grouped.row_for(kind, index, receipt["point"], request["malformed"],
                                    f"changed-{receipt['point']}" if intervention else "initial",
                                    "intervention" if intervention else "observation", receipt["rejected"]))
    descriptor = grouped.context(kind, 3, 1)
    before = marginal(direct, 3)
    if not 0 < before < 1 or not supported_relation(rows, descriptor):
        return direct, None
    _, probabilities, support = memory.project(rows).scores((descriptor,))
    if not bool(support[0]):
        return direct, None
    candidate = float(probabilities[0])
    return distribution(tuple(weight * (candidate / before if bit(mask, 3) else (1 - candidate) / (1 - before))
                              for mask, weight in enumerate(direct))), candidate


def decisions(memory, episode, captures, empirical, structured):
    evidence = tuple((packet["point"], packet["rejected"]) for packet in captures if packet["request"]["malformed"])
    panel = episode // PER_PANEL
    kind = episode % PER_PANEL % len(signed.TOOLS)
    direct = condition(structured, evidence)
    axis, prior = axis_posterior(memory, kind, captures, direct)
    beliefs = {"empirical": condition(empirical, evidence), "structured": direct, "axis": axis,
               "oracle": condition(known_prior(panel), evidence)}
    selected = {reader: choose(belief) for reader, belief in beliefs.items()}
    selected.update(structuredAtAxis=selected["axis"], axisAtStructured=selected["structured"], alwaysNew=4)
    return beliefs, selected, prior


def reader(arm):
    return {"axisAtStructured": "axis", "structuredAtAxis": "structured", "alwaysNew": "structured"}.get(arm, arm)


def summarize(rows):
    results = {}
    for label, cohort in (("all", rows), ("familiar", rows[:PER_PANEL]), ("switched", rows[PER_PANEL:])):
        observed, expected, calls, comparisons = {}, {}, {}, {}
        for arm in ARMS:
            losses = [mean((p - outcome["rejected"]) ** 2 for p, outcome in
                           zip(row["forecast"][arm], row["outcomes"], strict=True)) for row in cohort]
            observed[arm] = losses
            expected[arm] = mean(row["expected"][arm] for row in cohort)
            calls[arm] = sum(row["selected"][arm] == 4 for row in cohort)
        for arm in ("empirical", "structured", "structuredAtAxis", "axisAtStructured"):
            deltas = [base - candidate for base, candidate in zip(observed[arm], observed["axis"], strict=True)]
            comparisons[arm] = {"gain": mean(deltas), "interval": grouped.confidence_interval(deltas)}
        results[label] = {"sites": len(cohort), "brier": {arm: mean(value) for arm, value in observed.items()},
                          "expectedBrier": expected, "axisOver": comparisons, "newFieldCalls": calls,
                          "maxExpectedGainOverStructured": expected["structured"] - expected["oracle"],
                          "axisUsed": sum(row["axisPrior"] is not None for row in cohort)}
    return results


def evaluate(memory, calls, release):
    empirical, structured, fitted = development_priors()
    rows, models = [], []
    for episode in range(2 * PER_PANEL):
        kind = episode % PER_PANEL % len(signed.TOOLS)
        transport = ("openapi", "mcp")[episode // len(signed.TOOLS) % 2]
        call = calls[transport]
        captures = [take(call, episode, point, False, point) for point in range(4)]
        captures += [take(call, episode, point, True, 10 + point) for point in range(3)]
        beliefs, selected, prior = decisions(memory, episode, captures, empirical, structured)
        expected = {arm: risk(beliefs["oracle"], beliefs[reader(arm)], action) for arm, action in selected.items()}
        rows.append({"episode": episode, "tool": signed.TOOLS[kind], "transport": transport,
                     "observations": captures, "selected": selected, "axisPrior": prior, "expected": expected})
        models.append(beliefs)
    plan_seal = grouped.seal(rows)
    for row, beliefs in zip(rows, models, strict=True):
        episode, call = row["episode"], calls[row["transport"]]
        actual = {action: take(call, episode, action, True, 20 + action)
                  for action in sorted(set(row["selected"].values()))}
        row["interventions"] = list(actual.values())
        row["forecast"] = {arm: predict(condition(beliefs[reader(arm)], ((action, actual[action]["rejected"]),)))
                           for arm, action in row["selected"].items()}
    forecast_seal = grouped.seal(rows)
    for row in rows:
        episode, call = row["episode"], calls[row["transport"]]
        row["outcomes"] = [take(call, episode, point, True, 30 + point) for point in QUERIES]
        assert [packet["rejected"] for packet in row["outcomes"]] == [bit(world(episode)[1], point) for point in QUERIES]
    assert plan_seal == grouped.seal([{k: v for k, v in row.items() if k not in
                                      ("interventions", "forecast", "outcomes")} for row in rows])
    assert forecast_seal == grouped.seal([{k: v for k, v in row.items() if k != "outcomes"} for row in rows])
    corrections = []
    for row, original in zip(rows[::8], models[::8], strict=True):
        episode, call = row["episode"], calls[row["transport"]]
        stored = row["observations"][-1]
        wrong = dict(stored, rejected=stored["rejected"] ^ 1)
        changed, change_plan, _ = decisions(memory, episode, [*row["observations"][:-1], wrong], empirical, structured)
        actual = take(call, episode, stored["point"], True, 80 + stored["point"])
        restored, plan, prior = decisions(memory, episode, [*row["observations"][:-1], actual], empirical, structured)
        assert actual["rejected"] == stored["rejected"] and restored == original
        assert plan == row["selected"] and prior == row["axisPrior"] and changed["axis"] != restored["axis"]
        corrections.append({"episode": episode, "replay": actual, "axisPlanChanged": change_plan["axis"] != plan["axis"]})
    return {"run": RUN, "release": release, "weights": memory.weights_digest, "fittedTransitions": fitted,
            "planSeal": plan_seal, "forecastSeal": forecast_seal, "summary": summarize(rows), "rows": rows,
            "corrections": corrections}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(provider, name="Three option validation", structured=True, payload_model=Probe)
        return
    memory = AxisMemory.load(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(memory, dict.fromkeys(("openapi", "mcp"), lambda request: provider(**request)), original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "planSeal": result["planSeal"],
                          "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with (grouped.http_tool(provider, published=API, endpoint=ROUTE, structured=True) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(memory, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
