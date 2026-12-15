"""Measure whether a verified route permits reuse of signed parser relations."""

import argparse
import gzip
import json
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from typing import Literal

import rtm_clean_input_admission as geometry
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_signed_stage_cause_diagnostic as signed
import rtm_stage_experience_mixture as experience
import rtm_stage_release_calibration as calibration
import rtm_staged_relation_prior as memory
import torch
from pydantic import BaseModel, ConfigDict, Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import (
    ToolProtocolError,
    stage_receipt,
    stage_signature_payload,
    verify_stage_signatures,
)

RUN = 601
NAMESPACE = "rtm/601/effective-route-memory"
ROUTE = "/v1/resolve-or-validate"
PANELS = ("published", "unannounced", "perProfile")
PER_PANEL = 256
ARMS = ("verifiedExperience", "additionalParser", "additionalParserPooled", "declaredRoute",
        "verifiedDirect", "verifiedEmpiricalBoth", "verifiedLearnedBoth", "verifiedPooled", "beforeWitness")


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=PER_PANEL * len(PANELS))
    profile: int = Field(ge=0, lt=4)
    sequence: int = Field(ge=0, lt=256)
    phase: Literal["initial", "inspection", "current", "declared", "outcome"]


API = {"openapi": "3.1.0", "info": {"title": "Read-only parser route and validation", "version": "1"},
       "paths": {ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Request.model_json_schema()}}}}}}}


@dataclass(frozen=True)
class Policy:
    panel: str
    gate: int
    parsers: tuple[int, int]
    published: int
    overrides: int
    query: int
    choices: tuple[int, ...]
    tool: int


@cache
def catalog():
    groups = [defaultdict(list) for _ in range(2)]
    for cohort in geometry.COHORTS:
        for lane, words in enumerate(calibration.partition(cohort)):
            for word in words:
                gate = word & 15
                if gate:
                    groups[lane][gate].append(word >> 4)
    shared = sorted(groups[0].keys() & groups[1].keys())
    return {gate: tuple(tuple(group[gate]) for group in groups) for gate in shared}


@cache
def world(episode, *, namespace=NAMESPACE):
    panel, site = divmod(episode, PER_PANEL)
    rng = Random(f"{namespace}/{episode}")
    gate = rng.choice(tuple(catalog()))
    parsers = tuple(rng.choice(options) for options in catalog()[gate])
    query = rng.choice([point for point in range(4) if gate & (1 << point)])
    choices = tuple(rng.sample([point for point in range(4) if point != query], 3))
    overrides = (0, 15, rng.randrange(1, 15))[panel]
    return Policy(PANELS[panel], gate, parsers, rng.randrange(2), overrides, query, choices, 3 + site % 2)


def resolve_route(policy, profile, *, published=False, preview=None):
    """Use the same immutable per-profile resolver in dry and actual calls."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE routes (profile INTEGER, priority INTEGER, path INTEGER, PRIMARY KEY (profile, priority))")
        db.execute("INSERT INTO routes VALUES (?, 0, ?)", (profile, policy.published))
        if policy.overrides & (1 << profile):
            db.execute("INSERT INTO routes VALUES (?, 1, ?)", (profile, 1 - policy.published))
        if preview is not None:
            db.execute("INSERT INTO routes VALUES (?, 2, ?)", (profile, preview))
        priority = 0 if published else 2
        row = db.execute("SELECT path FROM routes WHERE profile=? AND priority<=? ORDER BY priority DESC LIMIT 1",
                         (profile, priority)).fetchone()
        return row[0]


def provider(role, *, case_world=world, namespace=NAMESPACE, stable_input=False, policy_version=None, evidence_scope=None,
             parser_executor=experience.execute_parser, **request):
    policy = case_world(request["episode"])
    point, phase = request["profile"], request["phase"]
    previous, steps = 0, []
    if phase == "initial":
        previous = int(not geometry.admission(bool(policy.gate & (1 << point))))
        steps.append(["approval", 0, previous])
    if not previous:
        preview = request["path"] if phase == "preview" else None
        resolved = resolve_route(policy, point, published=phase == "declared", preview=preview)
        dispatch = {"declared": "declaration", "preview": "preview-dispatch"}.get(phase, "dispatch")
        steps.append([dispatch, previous, resolved])
        if phase in ("initial", "inspection", "outcome", "preview"):
            strict = bool(policy.parsers[resolved] & (1 << point))
            identifier = request["episode"] * 256 + (point if stable_input else request["sequence"])
            outcome = parser_executor(policy.tool, strict, True, identifier)
            steps.append(["parser", resolved, outcome])
    digest, plan, version, scope = signed.context(role, request, namespace)
    packet = {"point": point, "executed_steps": [step[0] for step in steps], "executed_transitions": steps,
              "receipt": {"attempt": plan, "scope": evidence_scope or scope, "request_sha256": digest,
                          "policy_version": policy_version or version,
                          "outcome": 0, "status": "completed"}}
    packet["signature"] = signed.signer(role, namespace).sign(stage_signature_payload(packet, plan)).hex()
    return packet


def observe(role, request, packet, *, namespace=NAMESPACE, policy_version=None, evidence_scope=None):
    digest, plan, version, scope = signed.context(role, request, namespace)
    stage_receipt(packet, request["profile"], policy_version or version, scope=evidence_scope or scope, request_sha256=digest)
    if packet["receipt"]["attempt"] != plan:
        raise ToolProtocolError("The route receipt belongs to a different diagnostic.")
    verify_stage_signatures((packet,), plan, signed.signer(role, namespace).public_key().public_bytes_raw().hex())
    values = {step: after for step, _, after in packet["executed_transitions"]}
    phase = request["phase"]
    if phase == "initial":
        expected = ["approval"] if values.get("approval") else ["approval", "dispatch", "parser"]
    else:
        expected = {"current": ["dispatch"], "declared": ["declaration"], "inspection": ["dispatch", "parser"],
                    "outcome": ["dispatch", "parser"], "preview": ["preview-dispatch", "parser"]}[phase]
    if packet["executed_steps"] != expected:
        raise ToolProtocolError("The provider did not execute the requested diagnostic stages.")
    if phase == "preview" and values["preview-dispatch"] != request["path"]:
        raise ToolProtocolError("The provider did not execute the approved preview dispatch.")
    return {"request": request, "packet": packet, "values": values}


def capture(calls, episode, phase, point, sequence):
    role = stage.route(episode)
    request = {"episode": episode, "profile": point, "sequence": sequence, "phase": phase}
    return observe(role, request, calls[role](request))


def states(initial, diagnostics, *, include_pool=True):
    approval = [row["values"]["approval"] for row in initial]
    evidence = [(item["values"].get("dispatch", item["values"].get("preview-dispatch")),
                 item["request"]["profile"], item["values"]["parser"])
                for item in (*initial, *diagnostics) if "parser" in item["values"]]
    routed = tuple(memory.write(approval, ((point, value) for observed, point, value in evidence if observed == route))
                   for route in (0, 1))
    pooled = memory.write(approval, ((point, value) for _, point, value in evidence)) if include_pool else None
    return routed, pooled


def posterior(models, route, routed, query):
    return memory.probability(models[route], routed[route], query)


def no_route(models, routed, query):
    votes = tuple(1 + state[1].bit_count() for state in routed)
    return sum(weight * posterior(models, route, routed, query) for route, weight in enumerate(votes)) / sum(votes)


def distributions(args):
    archive = stage.load_archive(args.calibration)
    assert archive["evidenceSeal"] == json.loads(args.calibrator.read_text())["evidenceSeal"]
    base = calibration.distributions(args.calibrator, args.source)
    counts = calibration.empirical_counts(calibration.verify_calibration(archive))
    combined = counts + experience.PSEUDO_EXPERIENCES * base["targetOnly"]
    combined /= combined.sum(axis=-1, keepdims=True)
    return {"policy": (combined, base["targetOnly"]), "direct": (base["directEmpirical"], base["uniform"]),
            "empirical": (base["directEmpirical"],) * 2, "learned": (base["targetOnly"],) * 2,
            "pooled": combined}, archive["evidenceSeal"]


def calibration_correction(calls, episode, query, actual, estimate, models, routed):
    wrong = posterior(models, 1 - actual, routed, query)
    receipt = capture(calls, episode, "current", query, 80)
    restored = receipt["values"]["dispatch"]
    assert restored == actual and posterior(models, restored, routed, query) == estimate
    return receipt, abs(estimate - wrong) > 1e-12


def summarize(rows, *, arms=ARMS):
    report = {}
    for group in ("all", *PANELS, "oldRoute", "newRoute", *experience.TOOLS[3:]):
        selected = [row for row in rows if group in ("all", row["panel"], row["routeGroup"], row["tool"])]
        losses = {arm: [(row["p"][arm] - row["actual"]["values"]["parser"])**2 for row in selected] for arm in arms}
        differences = {arm: [control - candidate for control, candidate in zip(losses[arm], losses[arms[0]], strict=True)]
                       for arm in arms[1:]}
        report[group] = {"cases": len(selected), "brier": {arm: mean(losses[arm]) for arm in arms},
                         "gain": {arm: [mean(delta), grouped.confidence_interval(delta)] for arm, delta in differences.items()}}
    return report


def evaluate(args, calls, release):
    models, evidence = distributions(args)
    rows = []
    for episode in range(PER_PANEL * len(PANELS)):
        policy = world(episode)
        query = policy.query
        collect = partial(capture, calls, episode)
        initial = [collect("initial", point, point) for point in range(4)]
        assert initial[query]["values"] == {"approval": 1}
        order = sorted(policy.choices, key=lambda point: "parser" in initial[point]["values"])
        first, second = order[:2]
        witness = collect("inspection", first, 32)
        # Freeze the alternative plans before any of their results are requested.
        plan = grouped.seal({"initial": initial, "common": witness, "query": query, "otherParser": second})
        actual_route = collect("current", query, 40)
        declaration = collect("declared", query, 41)
        other = collect("inspection", second, 42)
        route = actual_route["values"]["dispatch"]
        declared = declaration["values"]["declaration"]
        routed, pooled = states(initial, (witness,))
        expanded, expanded_pooled = states(initial, (witness, other))
        p = {"verifiedExperience": posterior(models["policy"], route, routed, query),
             "additionalParser": no_route(models["policy"], expanded, query),
             "additionalParserPooled": memory.probability(models["pooled"], expanded_pooled, query),
             "declaredRoute": posterior(models["policy"], declared, routed, query),
             "verifiedDirect": posterior(models["direct"], route, routed, query),
             "verifiedEmpiricalBoth": posterior(models["empirical"], route, routed, query),
             "verifiedLearnedBoth": posterior(models["learned"], route, routed, query),
             "verifiedPooled": memory.probability(models["pooled"], pooled, query),
             "beforeWitness": no_route(models["policy"], routed, query)}
        row = {"episode": episode, "panel": policy.panel, "tool": experience.TOOLS[policy.tool], "query": query,
               "transport": stage.route(episode), "routeGroup": "newRoute" if route else "oldRoute", "planSeal": plan,
               "initial": initial, "common": witness, "current": actual_route, "declared": declaration, "otherParser": other, "p": p}
        if episode % 8 == (episode // 8) % 8:
            receipt, changed = calibration_correction(calls, episode, query, route, p[ARMS[0]], models["policy"], routed)
            row.update(correction=receipt, changedBeforeCorrection=changed)
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        row["actual"] = capture(calls, row["episode"], "outcome", row["query"], 100)
        assert row["actual"]["values"]["dispatch"] == row["current"]["values"]["dispatch"]
    assert seal == grouped.seal([{key: value for key, value in row.items() if key != "actual"} for row in rows])
    return {"run": RUN, "release": release, "forecastSeal": seal, "evidenceSeal": evidence,
            "calibratorSha256": sha256(args.calibrator.read_bytes()).hexdigest(), "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibrator", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Verified parser route", structured=True, payload_model=Request)
        return
    if args.audit:
        archive = stage.load_archive(args.audit)
        calls = {role: partial(lambda transport, request: provider(transport, **request), role) for role in stage.TRANSPORTS}
        replay = evaluate(args, calls, archive["release"])
        assert json.loads(json.dumps(replay)) == archive
        print(json.dumps({"rows": len(replay["rows"]), "seal": replay["forecastSeal"]}))
        return
    with (persistent_http_tool(publication=API, provider=partial(provider, "openapi"), endpoint=ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate(args, {"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
