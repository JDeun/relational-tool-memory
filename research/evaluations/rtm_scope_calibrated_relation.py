"""Update a joint relation memory from independent native scope references."""

import argparse
from functools import cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from pydantic import Field
import torch

from rtm_matched_route_revalidation import persistent_http_tool
import rtm_grouped_memory_training as grouped
import rtm_native_sequential_control as reference
import rtm_paired_route_acquisition as base
from rtm_probe_identifiability import blind_transcripts
import rtm_signed_route_transfer as signed
import rtm_symmetric_route_memory as symmetry
import rtm_third_field_acquisition as third

RUN = 569
NAMESPACE = "rtm/569/observed-scope-calibration"
SCOPES = 48
SCREEN_LIMIT, HISTORY, HELD = 256, 32, 32
STRIDE = SCREEN_LIMIT + HELD
ARMS = ("relation", "direct", "calibratedRelation", "calibratedDirect", "calibratedExact")
take = partial(third.take, namespace=NAMESPACE)


class Probe(base.Probe):
    episode: int = Field(ge=0, lt=SCOPES * STRIDE)


API = {
    **base.API,
    "info": {"title": "Scope-conditioned native validation", "version": "1"},
    "paths": {third.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
        "schema": Probe.model_json_schema(),
    }}}}}},
}


@cache
def case(episode):
    scope = episode // STRIDE
    replicate, panel = divmod(scope, len(base.PANELS))
    rng = Random(f"{NAMESPACE}/{episode}")
    initial = tuple(rng.randrange(2) for _ in range(3))
    law = base.law(initial, base.RELIABILITY[panel], panel != 2)
    return replicate % len(signed.TOOLS), initial, rng.choices(range(16), weights=law, k=1)[0]


def provider(*, episode, first_option, second_option, malformed, sequence, compatibility_option=False):
    point = 4 * compatibility_option + 2 * first_option + second_option
    assert point < 7
    kind, values, mask = case(episode)
    rejected = values[point] if point < 3 else third.bit(mask, base.PROFILES.index(point))
    outcome = signed.native(kind, bool(malformed and rejected), episode * 256 + sequence)
    receipt = sha256(f"{NAMESPACE}/{episode}/{point}/{int(malformed)}/{sequence}/{outcome}".encode()).hexdigest()
    return {"rejected": outcome, "receipt": receipt}


def collect_history(call, scope):
    candidates, valid = [], []
    for offset in range(SCREEN_LIMIT):
        row = reference.reference(call, scope * STRIDE + offset, collect=take, screen_first=True)
        candidates.append(row)
        if "reference" in row:
            valid.append(row)
        if len(valid) == HISTORY:
            break
    assert len(valid) == HISTORY
    return candidates, valid


def match(row):
    return row["intervention"]["rejected"] == row["reference"]["rejected"]


@cache
def quality_prior(agreements):
    _, calibration = blind_transcripts()
    likelihood = [p ** agreements * (1 - p) ** (HISTORY - agreements) for p in
                  (calibration[key] for key in base.PANELS)]
    return tuple(float(probability) for probability in third.distribution(likelihood))


def pooled(values, weights):
    laws = (base.law(values, reliability, panel != 2) for panel, reliability in enumerate(base.RELIABILITY))
    return tuple(sum(p * r for p, r in zip(column, weights, strict=True)) for column in zip(*laws, strict=True))


def choices(models, direct, kind, values, weights):
    relation = symmetry.equivariant(models, kind, values)["relation"]
    empirical = direct[base.contrasts(values)]
    blind, calibrated = pooled(values, (1 / 3,) * 3), pooled(values, weights)
    factors = tuple(p / q for p, q in zip(calibrated, blind, strict=True))
    updated = [third.distribution(tuple(p * factor for p, factor in zip(prior, factors, strict=True)))
               for prior in (relation, empirical)]
    beliefs = dict(zip(ARMS, (relation, empirical, *updated, calibrated), strict=True))
    plans = {name: base.choose(prior) for name, prior in beliefs.items()}
    return beliefs, plans


def forecast(beliefs, plans, actions):
    return {arm: base.forecasts(base.conditional(beliefs[arm], action, actions[action]))
            for arm, action in plans.items()}


def summary(records):
    report = {}
    for panel in ("all", *base.PANELS):
        selected = [row for row in records if panel in ("all", row["panel"])]
        scores = {}
        for arm in ARMS:
            scores[arm] = [mean((p - value["rejected"]) ** 2 for row in scope["forecasts"] for p, value in
                                zip(row["forecast"][arm], row["outcomes"], strict=True))
                           for scope in selected]
        gains = {}
        for control, candidate in (("relation", "calibratedRelation"), ("direct", "calibratedDirect"),
                                   ("calibratedDirect", "calibratedRelation"),
                                   ("calibratedExact", "calibratedRelation")):
            paired = [p - q for p, q in zip(scores[control], scores[candidate], strict=True)]
            gains[f"{candidate}Over{control}"] = {"gain": mean(paired), "interval": grouped.confidence_interval(paired)}
        report[panel] = {"scopes": len(selected), "scores": {k: mean(v) for k, v in scores.items()}, "gains": gains,
                         "assessments": sum(scope["calibrationCalls"] for scope in selected),
                         "workloadCalls": sum(len(row["initial"]) + len(row["interventions"]) + len(row["outcomes"])
                                              for scope in selected for row in scope["forecasts"])}
    return report


def evaluate(models, metadata, calls, release):
    _, direct = base.fitted_direct()
    scopes, beliefs_by_scope = [], []
    for scope in range(SCOPES):
        replicate, panel = divmod(scope, len(base.PANELS))
        transport = ("openapi", "mcp")[(replicate // 4 + replicate) % 2]
        call = calls[transport]
        history, valid = collect_history(call, scope)
        agreements = sum(map(match, valid))
        weights = quality_prior(agreements)
        count = sum(len(row["initial"]) + (2 if "reference" in row else 0) for row in history)
        record = {"scope": scope, "panel": base.PANELS[panel], "transport": transport, "agreed": agreements,
                  "qualityPrior": weights, "history": history, "calibrationCalls": count, "forecasts": []}
        scope_beliefs = []
        for index in range(HELD):
            episode = scope * STRIDE + SCREEN_LIMIT + index
            initial = [take(call, episode, point, True, point) for point in range(3)]
            values = tuple(packet["rejected"] for packet in initial)
            beliefs, plans = choices(models, direct, replicate % len(signed.TOOLS), values, weights)
            record["forecasts"].append({"episode": episode, "initial": initial, "plans": plans})
            scope_beliefs.append(beliefs)
        scopes.append(record)
        beliefs_by_scope.append(scope_beliefs)
    plan_seal = grouped.seal(scopes)
    for scope, scope_beliefs in zip(scopes, beliefs_by_scope, strict=True):
        call = calls[scope["transport"]]
        for row, beliefs in zip(scope["forecasts"], scope_beliefs, strict=True):
            actual = {action: take(call, row["episode"], base.PROFILES[action], True, 10 + action)
                      for action in sorted(set(row["plans"].values()))}
            row["interventions"] = list(actual.values())
            row["forecast"] = forecast(beliefs, row["plans"], {action: packet["rejected"] for action, packet in actual.items()})
    forecast_seal = grouped.seal(scopes)
    corrections = []
    for scope, reference_beliefs in zip(scopes, beliefs_by_scope, strict=True):
        call = calls[scope["transport"]]
        for row in scope["forecasts"]:
            row["outcomes"] = [take(call, row["episode"], point, True, 20 + point) for point in base.PROFILES[2:]]
        known = next(row for row in scope["history"] if "reference" in row)
        previous = known["reference"]
        first = scope["forecasts"][0]
        values = tuple(packet["rejected"] for packet in first["initial"])
        kind = (scope["scope"] // len(base.PANELS)) % len(signed.TOOLS)
        wrong, _ = choices(models, direct, kind, values, quality_prior(scope["agreed"] + (1 - 2 * match(known))))
        corrected = take(call, known["episode"], previous["point"], True, 84)
        recalibrated = scope["agreed"] - match(known) + (known["intervention"]["rejected"] == corrected["rejected"])
        restored, planned = choices(models, direct, kind, values, quality_prior(recalibrated))
        assert restored == reference_beliefs[0] and restored["calibratedRelation"] != wrong["calibratedRelation"]
        active = {base.PROFILES.index(packet["point"]): packet["rejected"] for packet in first["interventions"]}
        assert planned == first["plans"] and forecast(restored, planned, active) == first["forecast"]
        corrections.append({"scope": scope["scope"], "receipt": corrected})
    for seal, removed in ((plan_seal, {"forecast", "interventions", "outcomes"}), (forecast_seal, {"outcomes"})):
        available = [dict(scope, forecasts=[{k: v for k, v in row.items() if k not in removed}
                                          for row in scope["forecasts"]]) for scope in scopes]
        assert seal == grouped.seal(available)
    return {"run": RUN, "release": release, "training": metadata, "summary": summary(scopes),
            "planSeal": plan_seal, "forecastSeal": forecast_seal, "scopes": scopes, "corrections": corrections}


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
        grouped.stdio(provider, name="Scope-conditioned native validation", structured=True, payload_model=Probe)
        return
    models, metadata = base.load_models(args.weights)
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(models, metadata, dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req)),
                          original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"scopes": len(result["scopes"]), "planSeal": result["planSeal"],
                          "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with (persistent_http_tool(publication=API, provider=provider, endpoint=third.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(models, metadata, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
