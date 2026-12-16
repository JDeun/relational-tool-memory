"""Infer a parser revision from signed executions of the same policy instance."""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from typing import Literal

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_revision_information as diagnostic
import rtm_parser_source_experience as experience
import rtm_parser_source_transfer as transfer
import rtm_query_memory_retest as retest
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision
import torch
from pydantic import BaseModel, ConfigDict, Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

RUN = 664
NAMESPACE = "rtm/664/matched-version-witness"
PER_SCOPE = 8
SCOPES = 2 * len(experiment.PANELS)
CASES = PER_SCOPE * SCOPES
PER_NAMESPACE = PER_SCOPE * len(experiment.PANELS)
PATH = "/v1/version-parser/inspect"
VERSIONS = ("before", "after")
ARMS = (transfer.SHARED, "sameHistoryDirect")
CONTAMINATION = .005


class Request(experience.Request):
    episode: int = Field(ge=0, lt=CASES)
    sequence: int = Field(ge=0, le=16)
    epoch: Literal["approval", "before", "after"]


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    envelope: Request


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    checkpoint: Envelope


PUBLICATION = {"openapi": "3.1.0", "info": {"title": "Matched version parser witness", "version": "1"},
               "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
                   "schema": Envelope.model_json_schema()}}}}}}}


def namespace(episode, domain=None):
    return domain or f"{NAMESPACE}/{episode // PER_NAMESPACE}"


@cache
def context(episode, domain=None):
    scope, position = divmod(episode % PER_NAMESPACE, PER_SCOPE)
    world_namespace = namespace(episode, domain)
    identity = experiment.scope(scope, world_namespace)
    gates = Random(f"{world_namespace}/gates/{scope}").sample(experience.GATES, PER_SCOPE)
    return identity, gates[position]


def request_for(episode, epoch="approval", path=-1, point=0, *, domain=None):
    scope, gate = context(episode, domain)
    approval = epoch == "approval"
    if approval != (path == -1) or (approval and point != 0):
        raise ToolProtocolError("The request does not match the approved parser phase.")
    sequence = 0 if approval else 1 + 8 * VERSIONS.index(epoch) + 4 * path + point
    return {"episode": episode, "scope_id": scope, "gate": gate, "phase": "approvalContext" if approval else "preview",
            "path": path, "profile": point, "sequence": sequence, "epoch": epoch}


def episode_requests(episode, domain=None):
    return (request_for(episode, domain=domain), *(request_for(episode, epoch, path, point, domain=domain)
                                   for epoch in VERSIONS for path in (0, 1) for point in range(4)))


def panel(episode):
    return experiment.PANELS[episode // PER_SCOPE % len(experiment.PANELS)]


@cache
def policy(episode, epoch, domain=None):
    _, gate = context(episode, domain)
    family, change = panel(episode).split("/")
    rng = Random(f"{namespace(episode, domain)}/policy/{episode % PER_NAMESPACE}")
    allowed = local.catalog()[gate][int(family == "novel")]
    original = tuple(rng.choices(allowed, weights=[local.weight(gate, mask, branch) for mask in allowed])[0]
                     for branch in (0, 1))
    if epoch == "before":
        masks = original
    elif change == "independent":
        masks = tuple(rng.choice(allowed) for _ in range(2))
    else:
        order, invert = revision.TRANSFORMS[diagnostic.CHANGES[change]]
        masks = tuple(revision.transform(mask, order, invert) for mask in original)
    return routes.Policy(epoch, gate, masks, 0, 0, 0, (), 3 + episode // 2 % len(retest.TOOLS))


def version(epoch, domain=None):
    if domain and epoch == "after":
        return experiment.VERSION
    return f"rtm-parser-{epoch}-v1"


def provider(role, *, envelope=None, checkpoint=None, domain=None, parser_executor=retest.parse):
    request = envelope if role == "openapi" else checkpoint["envelope"]
    episode, epoch = request["episode"], request["epoch"]
    count = PER_NAMESPACE if domain else CASES
    if (not 0 <= episode < count or role != experience.transport(episode)
            or request != request_for(episode, epoch, request["path"], request["profile"], domain=domain)):
        raise ToolProtocolError("The approved policy instance and version do not match this parser request.")
    scope = f"{role}-{request['scope_id']}"
    world_namespace = namespace(episode, domain)
    if epoch == "approval":
        return experiment.approval_packet(role, request, scope, world_namespace)
    return routes.provider(role, case_world=partial(policy, epoch=epoch, domain=domain), namespace=world_namespace,
                           stable_input=True, evidence_scope=scope, parser_executor=parser_executor,
                           policy_version=version(epoch, domain), **request)


def verify(role, request, packet, domain=None):
    scope = f"{role}-{request['scope_id']}"
    epoch = request["epoch"]
    world_namespace = namespace(request["episode"], domain)
    if epoch == "approval":
        return experiment.observe_approval(role, request, packet, scope, world_namespace)
    return routes.observe(role, request, packet, namespace=world_namespace, policy_version=version(epoch, domain), evidence_scope=scope)


def capture(calls, domain=None):
    tape = []
    for episode in range(PER_NAMESPACE if domain else CASES):
        role = experience.transport(episode)
        tape.append([verify(role, request, calls[role](request), domain) for request in episode_requests(episode, domain)])
    return tape


def verified_pairs(tape, domain=None):
    assert len(tape) == (PER_NAMESPACE if domain else CASES)
    attempts = set()
    observations = defaultdict(list)
    for episode, row in enumerate(tape):
        role = experience.transport(episode)
        for event, expected in zip(row, episode_requests(episode, domain), strict=True):
            assert event["request"] == expected and event == verify(role, expected, event["packet"], domain)
            attempts.add(event["packet"]["receipt"]["attempt"])
        gate = row[0]["gate"]
        scope = row[0]["request"]["scope_id"]
        masks = []
        for group in range(4):
            values = [event["values"]["parser"] for event in row[1 + 4 * group:5 + 4 * group]]
            assert set(values) <= {0, 1}
            masks.append(sum(value << point for point, value in enumerate(values)))
        observations[scope].extend((route, gate, masks[route], masks[2 + route]) for route in (0, 1))
    assert set(map(len, observations.values())) == {2 * PER_SCOPE} and len(observations) == len(tape) // PER_SCOPE
    assert len(attempts) == len(tape) * 17
    expected = tape[0][1]["request"]
    denied = 0
    for substituted in (tape[0][9]["packet"], tape[2][1]["packet"]):
        try:
            verify(experience.transport(0), expected, substituted, domain)
        except ToolProtocolError:
            denied += 1
    assert denied == 2
    return observations, {"verifiedCalls": len(attempts), "substitutionsDenied": denied}


def infer(models, prior, evidence, *, linked):
    count = diagnostic.FAMILY_SIZE
    current, reversal = diagnostic.CHANGES["retained"], diagnostic.CHANGES["independent"]
    parents = np.r_[np.repeat(current, count), np.repeat(count + current, count), 2 * count]
    relaxed = np.r_[np.repeat(reversal, count), np.repeat(count + reversal, count), 2 * count]
    assert len(prior) == len(parents)
    logs = np.log(prior)
    for route, gate, before, after in evidence:
        values = models[route]
        old = values[parents, gate, before]
        if linked:
            matches = np.array([revision.transform(before, order, invert) == after for order, invert in revision.TRANSFORMS])
            diffuse = values[relaxed, gate, after]
            observed = np.tile(np.r_[matches, False], 2)
            chance = np.r_[np.where(np.tile(np.arange(count) == reversal, 2), diffuse[:-1],
                                   (1 - CONTAMINATION) * observed + CONTAMINATION * diffuse[:-1]), diffuse[-1]]
        else:
            chance = values[:, gate, after]
        logs += np.log(old * chance)
    return support.normalize(np.exp(logs - logs.max())).tolist()


def score(forecasts):
    assert len(forecasts) == SCOPES
    truth = {context(episode)[0]: panel(episode) for episode in range(0, CASES, PER_SCOPE)}
    results = {}
    for arm in ARMS:
        comparisons = {}
        for scheme in ("linked", "unlinked"):
            probabilities = []
            confident = confident_novel = 0
            for scope, entry in forecasts.items():
                selector = diagnostic.admitted(truth[scope], "supportAndRevisionKnown")
                index, = np.flatnonzero(selector)
                probability = entry[arm][scheme][index]
                probabilities.append(probability)
                confident += int(probability >= .85)
                confident_novel += int(truth[scope].startswith("novel/") and probability >= .85)
            comparisons[scheme] = {"jointConfidence": confident, "novelJointConfidence": confident_novel,
                                   "meanLogLoss": mean(-float(np.log(value)) for value in probabilities),
                                   "minimumTrueMass": min(probabilities)}
        paired, unlinked = comparisons["linked"], comparisons["unlinked"]
        results[arm] = comparisons | {"passes": paired["jointConfidence"] >= 14 and paired["novelJointConfidence"] >= 7
                                      and paired["meanLogLoss"] < unlinked["meanLogLoss"]}
    return {"scores": results, "proceedToPredictionTrial": all(item["passes"] for item in results.values())}


def evaluate(tape, offered, prior):
    observations, audit = verified_pairs(tape)
    forecasts = {scope: {arm: {scheme: infer(offered[arm], prior, evidence, linked=scheme == "linked")
                               for scheme in ("linked", "unlinked")} for arm in ARMS}
                 for scope, evidence in observations.items()}
    seal = grouped.seal(forecasts)
    return {"forecasts": forecasts, "forecastSeal": seal, "evidenceAudit": audit} | score(forecasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--expanded", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Matched version parser witness", structured=True, payload_model=Checkpoint)
    else:
        if not all((args.selection, args.history, args.source, args.expanded)):
            parser.error("Supply the verified historical, expanded source, and selection records")
        _, selection_seal = retest.model_choice(args)
        source = experiment.calibration_source(args.source)
        offered, prior, _, _ = transfer.models(stage.load_archive(args.history), stage.load_archive(args.expanded), source)
        expanded_seal = sha256(args.expanded.read_bytes()).hexdigest()
        if args.audit:
            archive = stage.load_archive(args.audit)
            assert archive["run"] == RUN and archive["namespace"] == NAMESPACE
            assert archive["expandedSha256"] == expanded_seal and archive["selectionSha256"] == selection_seal
            assert grouped.seal(archive["tape"]) == archive["evidenceSeal"]
            result = evaluate(archive["tape"], offered, prior)
            assert all(result[key] == archive[key] for key in result)
            print(json.dumps({key: value for key, value in result.items() if key != "forecasts"}, sort_keys=True, indent=2))
        else:
            if not args.release:
                parser.error("Supply the paired witness source release")
            with (persistent_http_tool(publication=PUBLICATION, endpoint=PATH, provider=partial(provider, "openapi")) as http,
                  grouped.mcp_tool(__file__, arguments=(), structured=True) as mcp):
                tape = capture({"openapi": lambda request: http({"envelope": request}),
                                "mcp": lambda request: mcp({"checkpoint": {"envelope": request}})})
            record = {"run": RUN, "namespace": NAMESPACE, "release": args.release, "tape": tape,
                      "evidenceSeal": grouped.seal(tape), "expandedSha256": expanded_seal, "selectionSha256": selection_seal}
            record.update(evaluate(tape, offered, prior))
            with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
                handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
