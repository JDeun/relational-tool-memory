"""Test whether a real isolated parser diagnostic resolves causal ambiguities."""

import argparse
import gzip
import json
import sys
from functools import cache
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from typing import Literal

import numpy as np
import rtm_clean_input_admission as memory
import rtm_grouped_memory_training as grouped
from pydantic import BaseModel, ConfigDict, Field
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 590
NAMESPACE = "rtm/590/stage-cause-diagnostic"
ARMS = ("noExtra", "fixedInspection", "adaptiveInspection", "sameEvidenceUniform", "sameEvidenceEmpirical",
        "sameEvidenceSeparate", "heldReference")
ROUTE = "/v1/staged-validation"
APPROVAL, PARSER = memory.TRUTH[:, :4], memory.TRUTH[:, 4:]
COMBINED = np.maximum(APPROVAL, PARSER)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=memory.PER_COHORT * len(memory.COHORTS))
    profile: int = Field(ge=0, lt=4)
    phase: Literal["initial", "inspection", "revised"]
    sequence: int = Field(ge=0, lt=256)


API = {"openapi": "3.1.0", "info": {"title": "Staged validation", "version": "1"},
       "paths": {ROUTE: {"post": {"requestBody": {"content": {"application/json": {"schema": Request.model_json_schema()}}}}}}}


@cache
def world(episode, *, namespace=NAMESPACE):
    panel, site = divmod(episode, memory.PER_COHORT)
    name = memory.COHORTS[panel]
    rng = Random(f"{namespace}/held/{episode}")
    word = rng.choice(memory.structure()[name]["held"])
    query = rng.randrange(4)
    possible = tuple(point for point in range(4) if point != query)
    return name, word, site % len(grouped.TOOLS), query, rng.choice(possible)


def identity(episode, profile, phase, sequence, outcome):
    return sha256(f"{NAMESPACE}/{episode}/{profile}/{phase}/{sequence}/{outcome}".encode()).hexdigest()


def provider(*, episode, profile, phase, sequence):
    _, word, kind, _, _ = world(episode)
    blocked = bool((word >> profile) & 1)
    strict = bool((word >> (4 + profile)) & 1)
    if phase == "initial" and not memory.admission(blocked):
        outcome = 1
    else:
        outcome = grouped.native(kind, strict, True, episode * 256 + sequence)
    return {"rejected": outcome, "receipt": identity(episode, profile, phase, sequence, outcome)}


def take(call, episode, profile, phase, sequence):
    request = {"episode": episode, "profile": profile, "phase": phase, "sequence": sequence}
    packet = call(request)
    assert packet.keys() == {"rejected", "receipt"} and type(packet["rejected"]) is int and packet["rejected"] in (0, 1)
    assert packet["receipt"] == identity(episode, profile, phase, sequence, packet["rejected"])
    return {**request, **packet}


def posterior(prior, ordinary, inspection=None, *, stages=None):
    values = prior * (COMBINED == ordinary).all(axis=1)
    if stages is not None:
        values *= (APPROVAL == stages).all(axis=1)
    if inspection is not None:
        point, outcome = inspection
        values *= PARSER[:, point] == outcome
    mass = values.sum()
    return values / mass if mass else None


def revised(prior, ordinary, inspection, query, *, stages=None):
    belief = posterior(prior, ordinary, inspection, stages=stages)
    return float(belief @ PARSER[:, query]) if belief is not None else None


def plan(prior, ordinary, query, *, stages=None):
    belief = posterior(prior, ordinary, stages=stages)
    targets = PARSER[:, query]
    current = float(belief @ targets)
    before = current * (1 - current)
    gains = {}
    for point in range(4):
        if point == query:
            continue
        residual = 0.
        total = 0.
        mean_after = 0.
        for outcome in (0, 1):
            branch = belief * (PARSER[:, point] == outcome)
            mass = float(branch.sum())
            if mass:
                rate = float(branch @ targets / mass)
                residual += mass * rate * (1 - rate)
                mean_after += mass * rate
                total += mass
        assert abs(total - 1) < 1e-12 and abs(mean_after - current) < 1e-12
        gains[point] = before - residual
    picked = max(gains, key=lambda point: (round(gains[point], 12), -point))
    return picked, gains


def predict(priors, oracle, ordinary, picked, fixed, inspections, query):
    joint = priors["jointMemory"]
    active = (picked, inspections[picked]["rejected"])
    common = (fixed, inspections[fixed]["rejected"])
    return {"noExtra": revised(joint, ordinary, None, query),
            "fixedInspection": revised(joint, ordinary, common, query),
            "adaptiveInspection": revised(joint, ordinary, active, query),
            "sameEvidenceUniform": revised(priors["uniform"], ordinary, active, query),
            "sameEvidenceEmpirical": revised(priors["empirical"], ordinary, active, query),
            "sameEvidenceSeparate": revised(priors["separateLanes"], ordinary, active, query),
            "heldReference": revised(oracle, ordinary, active, query)}


def summarize(rows):
    report = {}
    for group in ("all", *memory.COHORTS, "maskedAtQuery"):
        subset = [row for row in rows if group in ("all", row["cohort"]) or group == "maskedAtQuery" and row["maskedAtQuery"]]
        scores = {}
        for arm in ARMS:
            scores[arm] = [((.5 if (value := row["predictions"][arm]) is None else value) - row["outcome"]["rejected"]) ** 2
                           for row in subset]
        gains = {}
        for arm in ARMS:
            if arm != "adaptiveInspection":
                diffs = [a - b for a, b in zip(scores[arm], scores["adaptiveInspection"], strict=True)]
                gains[arm] = {"gain": mean(diffs), "interval": grouped.confidence_interval(diffs)}
        report[group] = {"policies": len(subset), "brier": {arm: mean(values) for arm, values in scores.items()},
                         "adaptiveOver": gains, "changedChoice": sum(row["picked"] != row["fixed"] for row in subset),
                         "possiblyMaskedBeforeInspection": sum(row["bothCausesCompatible"] for row in subset),
                         "physicallyMaskedAtQuery": sum(row["maskedAtQuery"] for row in subset),
                         "expectedGain": mean(row["expectedGain"] for row in subset)}
    return report


def evaluate(path, calls, release):
    priors = memory.priors(path)
    rows = []
    for episode in range(memory.PER_COHORT * len(memory.COHORTS)):
        name, _, tool, query, fixed = world(episode)
        transport = ("openapi", "mcp")[(episode // len(grouped.TOOLS)) % 2]
        call = calls[transport]
        initial = [take(call, episode, point, "initial", point) for point in range(4)]
        ordinary = [packet["rejected"] for packet in initial]
        picked, gains = plan(priors["jointMemory"], ordinary, query)
        seal = grouped.seal({"evidence": initial, "fixed": fixed, "picked": picked, "query": query})
        inspected = {point: take(call, episode, point, "inspection", 16 + offset)
                     for offset, point in enumerate(sorted({fixed, picked}))}
        oracle = np.isin(memory.WORDS, memory.structure()[name]["held"]).astype(float)
        oracle /= oracle.sum()
        before = posterior(priors["uniform"], ordinary)
        causes = np.unique(np.column_stack((APPROVAL[before > 0, query], PARSER[before > 0, query])), axis=0)
        forecasts = predict(priors, oracle, ordinary, picked, fixed, inspected, query)
        row = {"episode": episode, "cohort": name, "tool": grouped.TOOLS[tool], "transport": transport,
               "initial": initial, "query": query, "fixed": fixed, "picked": picked, "planSeal": seal,
               "bothCausesCompatible": bool(any((a, p) == (1, 0) for a, p in causes)
                                            and any((a, p) == (0, 1) for a, p in causes)),
               "expectedGain": gains[picked], "inspections": inspected, "predictions": forecasts}
        if episode % 8 == 0:
            original = inspected[picked]
            wrong = {**inspected, picked: {**original, "rejected": 1 - original["rejected"]}}
            before_repair = predict(priors, oracle, ordinary, picked, fixed, wrong, query)
            replay = take(call, episode, picked, "inspection", 80)
            repaired = predict(priors, oracle, ordinary, picked, fixed, {**inspected, picked: replay}, query)
            assert repaired == forecasts
            row["correction"] = {"replay": replay, "changedAdaptive": before_repair["adaptiveInspection"] != forecasts["adaptiveInspection"]}
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        outcome = take(calls[row["transport"]], row["episode"], row["query"], "revised", 100)
        row["outcome"] = outcome
        row["maskedAtQuery"] = row["initial"][row["query"]]["rejected"] == 1 and outcome["rejected"] == 0
    assert seal == grouped.seal([{key: value for key, value in row.items() if key not in ("outcome", "maskedAtQuery")} for row in rows])
    return {"run": RUN, "release": release, "priorSha256": sha256(path.read_bytes()).hexdigest(), "forecastSeal": seal,
            "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--stdio", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(provider, name="Staged cause diagnosis", structured=True, payload_model=Request)
    elif args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            archived = json.load(handle)
        calls = dict.fromkeys(("openapi", "mcp"), lambda req: provider(**req))
        result = evaluate(args.prior, calls, archived["release"])
        assert json.loads(json.dumps(result)) == archived
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
    else:
        with (persistent_http_tool(publication=API, provider=provider, endpoint=ROUTE) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            result = evaluate(args.prior, {"openapi": http, "mcp": mcp}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
            handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
