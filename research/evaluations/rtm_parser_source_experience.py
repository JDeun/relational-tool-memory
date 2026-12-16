"""Capture full parser relationships from an isolated, signed source workload."""

import argparse
import gzip
import json
import sys
from collections import Counter
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Literal

import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
from pydantic import BaseModel, ConfigDict, Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

RUN = 662
NAMESPACE = "rtm/662/signed-parser-source"
PER_GATE = 32
GATES = tuple(sorted(local.catalog()))
CASES = PER_GATE * len(GATES)
PATH = "/v1/source-parser/inspect"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=CASES)
    scope_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    gate: int = Field(ge=1, le=15)
    phase: Literal["approvalContext", "preview"]
    path: int = Field(ge=-1, le=1)
    profile: int = Field(ge=0, le=3)
    sequence: int = Field(ge=0, le=8)


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    envelope: Request


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    checkpoint: Envelope


PUBLICATION = {"openapi": "3.1.0", "info": {"title": "Source parser witness", "version": "1"},
               "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
                   "schema": Envelope.model_json_schema()}}}}}}}


def gate_for(episode):
    return GATES[episode // PER_GATE]


def transport(episode):
    return stage.TRANSPORTS[episode % len(stage.TRANSPORTS)]


def request_for(episode, path=-1, point=0):
    gate = gate_for(episode)
    scope = sha256(f"{NAMESPACE}/scope/{gate}".encode()).hexdigest()[:16]
    approval = path == -1
    return {"episode": episode, "scope_id": scope, "gate": gate, "phase": "approvalContext" if approval else "preview",
            "path": path, "profile": 0 if approval else point, "sequence": 0 if approval else 1 + path * 4 + point}


@lru_cache(maxsize=16)
def world(episode):
    gate = gate_for(episode)
    rng = Random(f"{NAMESPACE}/policy/{episode}")
    admitted = local.catalog()[gate][0]
    parsers = tuple(rng.choices(admitted, weights=[local.weight(gate, mask, lane) for mask in admitted])[0]
                    for lane in (0, 1))
    return routes.Policy("source", gate, parsers, 0, 0, 0, (), episode // len(stage.TRANSPORTS) % 3)


def provider(role, *, envelope=None, checkpoint=None):
    request = envelope if role == "openapi" else checkpoint["envelope"]
    episode = request["episode"]
    assert 0 <= episode < CASES
    if role != transport(episode) or request != request_for(episode, request["path"], request["profile"]):
        raise ToolProtocolError("Source witness does not match the registered parser workload.")
    evidence_scope = f"{role}-{request['scope_id']}"
    if request["phase"] == "approvalContext":
        return experiment.approval_packet(role, request, evidence_scope, NAMESPACE)
    return routes.provider(role, case_world=world, namespace=NAMESPACE, stable_input=True,
                           evidence_scope=evidence_scope, parser_executor=local.parse,
                           policy_version=experiment.VERSION, **request)


def verify(role, request, packet):
    scope = f"{role}-{request['scope_id']}"
    if request["phase"] == "approvalContext":
        return experiment.observe_approval(role, request, packet, scope, NAMESPACE)
    return routes.observe(role, request, packet, namespace=NAMESPACE, policy_version=experiment.VERSION,
                          evidence_scope=scope)


def episode_requests(episode):
    return (request_for(episode), *(request_for(episode, path, point) for path in (0, 1) for point in range(4)))


def capture(calls, release):
    rows = []
    for episode in range(CASES):
        role = transport(episode)
        rows.append([verify(role, request, calls[role](request)) for request in episode_requests(episode)])
    return {"run": RUN, "namespace": NAMESPACE, "release": release, "evidenceSeal": grouped.seal(rows),
            "physicalCalls": sum(map(len, rows)), "rows": rows}


def extract(archive):
    assert archive["run"] == RUN and archive["namespace"] == NAMESPACE
    rows = archive["rows"]
    assert len(rows) == CASES and archive["evidenceSeal"] == grouped.seal(rows)
    assert archive["physicalCalls"] == CASES * 9
    attempts, families = set(), set()
    by_role = Counter()
    samples = {0: [], 1: []}
    for episode, row in enumerate(rows):
        role = transport(episode)
        by_role[role] += 1
        for event, expected in zip(row, episode_requests(episode), strict=True):
            assert event["request"] == expected and event == verify(role, expected, event["packet"])
            attempts.add(event["packet"]["receipt"]["attempt"])
        gate = row[0]["gate"]
        for path in (0, 1):
            values = [entry["values"]["parser"] for entry in row[1 + path * 4:5 + path * 4]]
            assert all(value in (0, 1) for value in values)
            mask = sum(value << point for point, value in enumerate(values))
            samples[path].append((gate, 15, mask))
            families.add(local.family(gate, mask))
    assert len(attempts) == archive["physicalCalls"] and sum(by_role.values()) == CASES
    novel = {local.family(gate, mask) for gate in GATES for mask in local.catalog()[gate][1]}
    assert families.isdisjoint(novel)
    return samples, {"policies": CASES, "byTransport": dict(by_role), "byApprovalState": dict(Counter(gate_for(i) for i in range(CASES))),
                     "verifiedCalls": len(attempts), "observedFamilies": sorted(families), "overlapWithheldFamilies": []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Source parser witness", structured=True, payload_model=Checkpoint)
    elif args.audit:
        _, summary = extract(stage.load_archive(args.audit))
        print(json.dumps(summary, sort_keys=True, indent=2))
    else:
        if not args.release:
            parser.error("Supply the source capture release")
        with (persistent_http_tool(publication=PUBLICATION, endpoint=PATH, provider=partial(provider, "openapi")) as http,
              grouped.mcp_tool(__file__, arguments=(), structured=True) as mcp):
            result = capture({"openapi": lambda request: http({"envelope": request}),
                              "mcp": lambda request: mcp({"checkpoint": {"envelope": request}})}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
            handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
