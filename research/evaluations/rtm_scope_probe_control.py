"""Check whether independent outcomes can qualify a scope's learned probe reader."""

import argparse
from functools import cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

import torch
from pydantic import Field

import rtm_grouped_memory_training as grouped
import rtm_paired_route_acquisition as trial
import rtm_probe_identifiability as bound
import rtm_signed_route_transfer as signed
import rtm_third_field_acquisition as third

RUN = 559
NAMESPACE = "rtm/559/independent-scope-reference"
PANELS = ("familiar", "drift", "uninformative", "silentShift")
REPLICATES, SCREEN_LIMIT, TEST_PER_SCOPE = 8, 384, 32
SCOPES = REPLICATES * len(PANELS)
STRIDE = SCREEN_LIMIT + TEST_PER_SCOPE
METHODS = ("relation", "contrast")
take = partial(third.take, namespace=NAMESPACE)


class Probe(trial.Probe):
    episode: int = Field(ge=0, lt=SCOPES * STRIDE)


API = {
    **trial.API,
    "info": {"title": "Isolated validation across calibration and forecast scopes", "version": "1"},
    "paths": {third.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
        "schema": Probe.model_json_schema(),
    }}}}}},
}


@cache
def case(episode):
    scope, index = divmod(episode, STRIDE)
    replicate, panel = divmod(scope, len(PANELS))
    split = panel if panel < 3 else (2 if index >= SCREEN_LIMIT else 0)
    rng = Random(f"{NAMESPACE}/{episode}")
    initial = tuple(rng.randrange(2) for _ in range(3))
    policy = trial.law(initial, trial.RELIABILITY[split], split != 2)
    return replicate % len(signed.TOOLS), initial, rng.choices(range(16), weights=policy, k=1)[0]


def provider(*, episode, first_option, second_option, malformed, sequence, compatibility_option=False):
    point = 4 * compatibility_option + 2 * first_option + second_option
    assert point < 7
    kind, initial, mask = case(episode)
    rejected = initial[point] if point < 3 else third.bit(mask, trial.PROFILES.index(point))
    outcome = signed.native(kind, bool(malformed and rejected), episode * 256 + sequence)
    fingerprint = sha256(f"{NAMESPACE}/{episode}/{point}/{int(malformed)}/{sequence}/{outcome}".encode()).hexdigest()
    return {"rejected": outcome, "receipt": fingerprint}


def observe(call, episode):
    return [take(call, episode, point, True, point) for point in range(3)]


def calibrate(call, scope, sample, agreement):
    screening, pairs = [], []
    for index in range(SCREEN_LIMIT):
        episode = scope * STRIDE + index
        initial = observe(call, episode)
        screening.append(initial)
        values = tuple(packet["rejected"] for packet in initial)
        left, right = trial.contrasts(values)
        if left == right:
            continue
        action = 0 if left > right else 1
        intervention = take(call, episode, trial.PROFILES[action], True, 10)
        reference = take(call, episode, trial.PROFILES[2], True, 20)
        pairs.append({"episode": episode, "intervention": intervention, "reference": reference})
        if len(pairs) == sample:
            break
    matches = sum(pair["intervention"]["rejected"] == pair["reference"]["rejected"] for pair in pairs)
    return {"screening": screening, "pairs": pairs, "matches": matches,
            "admitted": len(pairs) == sample and matches >= agreement,
            "physicalCalls": 3 * len(screening) + 2 * len(pairs)}


def summarize(scopes):
    results = {}
    for name in PANELS:
        filtered = [scope for scope in scopes if scope["panel"] == name]
        scores = {}
        for gate in ("gated", "shadow"):
            scores[gate] = {}
            for arm in METHODS:
                values = [(.25 if not scope["calibration"]["admitted"] and gate == "gated" else
                           mean((prediction - result["rejected"]) ** 2 for prediction, result in
                                zip(row["forecast"][arm], row["outcomes"], strict=True)))
                          for scope in filtered for row in scope["forecasts"]]
                scores[gate][arm] = mean(values)
        results[name] = {"admitted": sum(scope["calibration"]["admitted"] for scope in filtered),
                         "matches": [scope["calibration"]["matches"] for scope in filtered],
                         "physicalCalibrationCalls": sum(scope["calibration"]["physicalCalls"] for scope in filtered),
                         "forecastPolicies": len(filtered) * TEST_PER_SCOPE, "brier": scores}
    return results


def scope_transport(scope):
    return ("openapi", "mcp")[(scope // len(PANELS) // 4 + scope // len(PANELS)) % 2]


def evaluate(models, metadata, calls, release):
    _, agreements = bound.blind_transcripts()
    control = bound.minimum_reference_control(agreements)
    raw, invariant = trial.fitted_direct()
    reports = []
    for scope in range(SCOPES):
        call = calls[scope_transport(scope)]
        calibration = calibrate(call, scope, control["labeledPolicies"], control["minimumAgreement"])
        reports.append({"scope": scope, "panel": PANELS[scope % len(PANELS)], "transport": scope_transport(scope),
                        "calibration": calibration, "forecasts": []})
    control_commitment = grouped.seal(reports)
    beliefs_by_scope = []
    for report in reports:
        scope = report["scope"]
        call = calls[report["transport"]]
        beliefs_by_case = []
        for index in range(TEST_PER_SCOPE):
            episode = scope * STRIDE + SCREEN_LIMIT + index
            initial = observe(call, episode)
            kind = (scope // len(PANELS)) % len(signed.TOOLS)
            values = tuple(packet["rejected"] for packet in initial)
            distributions = trial.candidate_beliefs(models, raw, invariant, kind, values)
            beliefs = {arm: distributions[arm] for arm in METHODS}
            plans = {arm: trial.choose(prior) for arm, prior in beliefs.items()}
            report["forecasts"].append({"episode": episode, "initial": initial, "planned": plans})
            beliefs_by_case.append(beliefs)
        beliefs_by_scope.append(beliefs_by_case)
    plan_seal = grouped.seal(reports)
    for report, beliefs_by_case in zip(reports, beliefs_by_scope, strict=True):
        call = calls[report["transport"]]
        for row, beliefs in zip(report["forecasts"], beliefs_by_case, strict=True):
            episode = row["episode"]
            probes = {action: take(call, episode, trial.PROFILES[action], True, 10 + action)
                      for action in sorted(set(row["planned"].values()))}
            row["interventions"] = list(probes.values())
            row["forecast"] = {arm: trial.forecasts(trial.conditional(beliefs[arm], action, probes[action]["rejected"]))
                               for arm, action in row["planned"].items()}
    forecast_seal = grouped.seal(reports)
    for report in reports:
        call = calls[report["transport"]]
        for row in report["forecasts"]:
            row["outcomes"] = [take(call, row["episode"], point, True, 20 + point) for point in trial.PROFILES[2:]]
            assert tuple(value["rejected"] for value in row["outcomes"]) == tuple(
                third.bit(case(row["episode"])[2], point) for point in (2, 3))
    assert control_commitment == grouped.seal([dict(report, forecasts=[]) for report in reports])
    assert plan_seal == grouped.seal([dict(report, forecasts=[{k: v for k, v in item.items()
                                                             if k not in ("interventions", "forecast", "outcomes")}
                                                            for item in report["forecasts"]]) for report in reports])
    assert forecast_seal == grouped.seal([dict(report, forecasts=[{k: v for k, v in item.items() if k != "outcomes"}
                                                                for item in report["forecasts"]]) for report in reports])
    return {"run": RUN, "release": release, "training": metadata, "control": control, "controlSeal": control_commitment,
            "planSeal": plan_seal, "forecastSeal": forecast_seal, "summary": summarize(reports), "scopes": reports}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(provider, name="Independent scope controls", structured=True, payload_model=Probe)
        return
    models, metadata = trial.load_models(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(models, metadata, dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req)),
                          original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"scopes": len(result["scopes"]), "controlSeal": result["controlSeal"],
                          "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with (grouped.http_tool(provider, published=API, endpoint=third.ROUTE, structured=True) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(models, metadata, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
