"""Bound selective route utility and validate status-specific calibration checks."""

import argparse
import gzip
import json
import sys
from fractions import Fraction
from itertools import product
from math import comb
from random import Random
from typing import Literal

from pydantic import BaseModel, Field

import rtm_current_route_control as route
import rtm_diagnostic_route_revalidation as prior
import rtm_matched_route_revalidation as matched
from rtm_learned_source_acquisition import seal
from rtm_service.adaptive_measurement import accept_challenge
from rtm_service.versioned_execution import request_identity, stage_measurement_value, stage_signature_payload
from rtm_signed_route_transfer import commitment, projection, signer, span

RUN = 545
NAMESPACE = "rtm/545/independent-control-calibration"
CHECKS = 384
PANELS = 8
FLOOR = Fraction(7, 8)
ALPHA = Fraction(1, 40)
HIGH, WEAK = Fraction(15, 16), Fraction(3, 4)
SCENARIOS = {"qualified": (HIGH, HIGH), "weak-specificity": (WEAK, HIGH), "weak-sensitivity": (HIGH, WEAK)}


class Preview(BaseModel):
    scenario: Literal["qualified", "weak-specificity", "weak-sensitivity"]
    panel: int = Field(ge=0, lt=PANELS)
    state: Literal[0, 1]
    index: int = Field(ge=0, lt=CHECKS)


class Request(BaseModel):
    preview: Preview
    attempt: str = Field(pattern="^[0-9a-f]{64}$")
    binding: str = Field(pattern="^[0-9a-f]{64}$")


API = {**prior.API, "paths": {prior.ROUTE: {"post": {"requestBody": {"content": {
    "application/json": {"schema": Request.model_json_schema()}}}}}}}


def tail(failures, p):
    return sum(comb(CHECKS, k) * (1 - p) ** k * p ** (CHECKS - k) for k in range(failures + 1))


def failure_limit():
    return next(k for k in range(CHECKS + 1) if tail(k, FLOOR) > ALPHA) - 1


def bounds():
    indices = (0, 1, 2, 3)
    tables, _ = route.controls(route.SELECTIVE)
    stationary = {label: route.brier_risk(route.population(reset, "repeat"), tables["repeat"], indices)
                  for label, reset in route.REGIMES.items()}

    def utility(specificity, sensitivity):
        return {label: stationary[label] - route.brier_risk(
            route.population(reset, "selective", (1 - specificity, sensitivity)), tables["selective"], indices)
            for label, reset in route.REGIMES.items()}

    corners = {f"{a},{b}": utility(a, b) for a, b in product((FLOOR, Fraction(1)), repeat=2)}
    assert all(gains["steadyRecent"] >= -Fraction(1, 200) and gains["silentChange"] >= Fraction(1, 100)
               for gains in corners.values())
    nominal, degraded = utility(HIGH, HIGH), utility(WEAK, WEAK)
    k = failure_limit()
    return {"floor": float(FLOOR), "checksPerState": CHECKS, "maxFailuresPerState": k,
            "nullTailPerState": float(tail(k, FLOOR)), "nullTailNextCount": float(tail(k + 1, FLOOR)),
            "jointPassIndependent": {name: float(tail(k, a) * tail(k, b)) for name, (a, b) in SCENARIOS.items()},
            "corners": {k: {name: float(value) for name, value in gains.items()} for k, gains in corners.items()},
            "fixedHighQuality": {name: float(value) for name, value in nominal.items()},
            "fixedWeakened": {name: float(value) for name, value in degraded.items()}}


def identity(query):
    return f'control-{query["scenario"]}-{query["panel"]}'


def provider_key(transport):
    return signer(f"r{RUN}-{transport}")


def provider(transport, *, preview, attempt, binding):
    scenario, panel, state, index = (preview[name] for name in ("scenario", "panel", "state", "index"))
    seeded = Random(f"{NAMESPACE}/{scenario}/{panel}/{state}/{index}")
    flips = seeded.random() >= SCENARIOS[scenario][state]
    observed = route.native(index % len(route.TOOLS), bool(state) ^ flips, index)
    version = identity(preview)
    receipt = {"attempt": attempt, "policy_version": version, "status": "completed", "outcome": 0,
               "scope": version, "request_sha256": request_identity(preview, {})}
    packet = {"receipt": receipt, "executed_steps": ["known-state-control"],
              "executed_transitions": span([("known-state-control", observed)])}
    signature = provider_key(transport).sign(stage_signature_payload(packet, binding))
    return {**packet, "signature": signature.hex()}


def evaluate(calls, release):
    quantitative = bounds()
    limit = quantitative["maxFailuresPerState"]
    counts = dict.fromkeys(calls, 0)
    groups = {}
    archive = {}
    for scenario in SCENARIOS:
        groups[scenario], archive[scenario] = [], []
        for panel in range(PANELS):
            failures, cases = [0, 0], []
            for state, index in product((0, 1), range(CHECKS)):
                transport = ("openapi", "mcp")[(index // len(route.TOOLS)) % 2]
                public = provider_key(transport).public_key().public_bytes_raw().hex()
                query = {"scenario": scenario, "panel": panel, "state": state, "index": index}
                version, request = identity(query), request_identity(query, {})
                binding = commitment(NAMESPACE, "calibration-plan", version, request)
                attempt = commitment(NAMESPACE, "sample", binding)
                packet = {**calls[transport]({"preview": query, "attempt": attempt, "binding": binding}), "point": 0}
                receipt = accept_challenge(packet, 0, version, version, public, request, binding)
                assert receipt["attempt"] == attempt
                outcome = stage_measurement_value(packet, 0, version, scope=version, request_sha256=request,
                                                  settings=projection("known-state-control"))
                failures[state] += int(outcome != state)
                cases.append({"query": query, "transport": transport, "signed": packet})
                counts[transport] += 1
            groups[scenario].append({"failures": failures, "eligible": all(x <= limit for x in failures)})
            archive[scenario].append(cases)
    assert groups["qualified"] and sum(panel["eligible"] for panel in groups["qualified"]) >= 7
    assert all(not panel["eligible"] for scenario in ("weak-specificity", "weak-sensitivity") for panel in groups[scenario])
    return {"run": RUN, "release": release, "bounds": quantitative, "calls": counts,
            "panelVerdicts": groups, "evidenceSeal": seal(archive), "panels": archive}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--audit")
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(bounds(), indent=2, sort_keys=True))
    elif args.stdio:
        prior.stdio(lambda **request: provider("mcp", **request), structured=True, payload_model=Request)
    elif args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as archive:
            archived = json.load(archive)
        calls = {name: lambda request, transport=name: provider(transport, **request) for name in ("openapi", "mcp")}
        assert evaluate(calls, archived["release"]) == archived
        print(json.dumps({k: archived[k] for k in ("run", "calls", "evidenceSeal", "panelVerdicts")}, sort_keys=True))
    else:
        if not args.release:
            parser.error("--evaluate requires --release")
        with matched.persistent_http_tool(publication=API, provider=lambda **request: provider("openapi", **request)) as http:
            with prior.mcp_tool(__file__, structured=True) as mcp:
                result = evaluate({"openapi": http, "mcp": mcp}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as compressed:
            compressed.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
