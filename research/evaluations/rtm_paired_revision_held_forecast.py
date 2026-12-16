"""Run the prospective same-evidence comparison after signed revision discovery."""

import argparse
import binascii
import bz2
import gzip
import json
import sys
from datetime import datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_joint_parser_qwen as qwen
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_paired_revision as paired
import rtm_parser_query_supervision as selection
import rtm_parser_source_transfer as transfer
import rtm_query_memory_retest as retest
import rtm_route_local_forecast as local
import torch
from pydantic import BaseModel, ConfigDict
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_staged_relation_prior import CELLS, MASKS, probability

from rtm_service.versioned_execution import ToolProtocolError

RUN = 665
TOOLS = ("bzip2-stream", "hexadecimal-text", "query-pairs", "iso-datetime")
PATH = "/v3/validation/inspect"
CANDIDATE = transfer.SHARED
ARMS = (CANDIDATE, *selection.CONTROLS)


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    envelope: paired.Request | experiment.Request


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    checkpoint: Envelope


PUBLICATION = {"openapi": "3.1.0", "info": {"title": "Held document validation witness", "version": "3"},
               "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
                   "schema": Envelope.model_json_schema()}}}}}}}


def namespace(split):
    return f"rtm/665/paired-revision-forecast/{split}"


def parse(tool, strict, malformed, sequence):
    marker = f"field_{sequence}"
    try:
        match TOOLS[tool - 3]:
            case "bzip2-stream":
                data = bz2.compress(marker.encode())
                (bz2.decompress if strict else bz2.BZ2Decompressor().decompress)(data[:-8] if malformed else data)
            case "hexadecimal-text":
                data = marker.encode().hex()
                if malformed:
                    data = data[:2] + " " + data[2:]
                (binascii.unhexlify if strict else bytes.fromhex)(data)
            case "query-pairs":
                parse_qs(f"key={marker}" + ("&unassigned" if malformed else ""), strict_parsing=strict)
            case "iso-datetime":
                separator = " " if malformed else "T"
                data = f"2026-01-02{separator}09:00:{sequence % 60:02}"
                if strict:
                    datetime.strptime(data, "%Y-%m-%dT%H:%M:%S")
                else:
                    datetime.fromisoformat(data)
    except (EOFError, OSError, ValueError):
        return 1
    return 0


def provider(role, *, split, envelope=None, checkpoint=None):
    request = envelope if role == "openapi" else checkpoint["envelope"]
    domain = namespace(split)
    if "epoch" in request:
        return paired.provider(role, envelope=envelope, checkpoint=checkpoint, domain=domain, parser_executor=parse)
    if request["episode"] < experiment.CALIBRATION_CASES:
        raise ToolProtocolError("Held forecasts require a separate registered policy instance.")
    return experiment.provider(role, namespace=domain, parser_executor=parse,
                               calibration_strategies=(holdout.PLANNER,), **request)


class RevisionMemory(torch.nn.Module):
    def __init__(self, models, posterior):
        super().__init__()
        self.scopes = {scope: index for index, scope in enumerate(sorted(posterior))}
        self.register_buffer("distributions", torch.as_tensor(np.stack([models[0], models[1]]), dtype=torch.float64))
        self.register_buffer("posterior", torch.as_tensor(np.stack([posterior[scope][CANDIDATE] for scope in self.scopes]),
                                                         dtype=torch.float64))
        self.register_buffer("masks", torch.arange(16, dtype=torch.long))
        self.register_buffer("addresses", qwen.query_addresses())

    def forward(self, rows):
        scope, route, gate, known, seen, query, remote_known, remote_seen = rows.T
        assert not torch.any(known & (1 << query)) and torch.all(gate & (1 << query))
        own_match = (self.masks & known[:, None]) == seen[:, None]
        remote_match = (self.masks & remote_known[:, None]) == remote_seen[:, None]
        remote = self.distributions[1 - route, :, gate] * remote_match[:, None]
        own = self.distributions[route, :, gate] * own_match[:, None]
        joint = (own * (self.posterior[scope] * remote.sum(dim=-1))[:, :, None]).sum(dim=1)
        mass = joint.sum(dim=-1, keepdim=True)
        assert torch.all(mass > 0)
        return (joint / mass).gather(1, self.addresses[query])


def address(row, memory, diagnostics):
    route = row["effective"]["values"]["dispatch"]
    scope = memory.scopes[row["effective"]["request"]["scope_id"]]
    states, _ = routes.states(row["initial"], diagnostics, include_pool=False)
    assert states[0][0] == states[1][0]
    return scope, route, *states[route], row["query"], *states[1 - route][1:]


def fitted(tape, domain, offered, prior):
    observations, audit = paired.verified_pairs(tape, domain)
    posterior = {scope: {name: np.asarray(paired.infer(offered[name], prior, pairs, linked=True)) for name in ARMS}
                 for scope, pairs in observations.items()}
    reset = {scope: {route: local.direct([(gate, 15, after) for lane, gate, _, after in pairs if route == lane])
                     for route in (0, 1)} for scope, pairs in observations.items()}
    return posterior, reset, audit


def numeric_forecasts(rows, offered, posterior, reset):
    forecasts = []
    for row in rows:
        route = row["effective"]["values"]["dispatch"]
        scope = row["effective"]["request"]["scope_id"]
        states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
        gate, known, seen = states[route]
        remote_gate, remote_known, remote_seen = states[1 - route]
        target = row["query"]
        assert gate == remote_gate and not known & (1 << target)
        own_match = (MASKS & known) == seen
        remote_match = (MASKS & remote_known) == remote_seen
        result = {}
        for name in ARMS:
            values = offered[name]
            remote = values[1 - route][:, gate, remote_match].sum(axis=-1)
            own = values[route][:, gate] * own_match
            distribution = (posterior[scope][name] * remote) @ own
            result[name] = float(distribution @ CELLS[:, target] / distribution.sum())
        result.update(resetDirect=probability(reset[scope][route], states[route], target), uniform=.5)
        forecasts.append(result)
    return forecasts


def binding(args):
    _, earlier = retest.model_choice(args)
    screen = json.loads(args.screen.read_bytes())
    assert screen["run"] == paired.RUN and screen["proceedToPredictionTrial"] and screen["identicalEvidence"]
    stage_result = json.loads(args.expanded_result.read_bytes())
    source_hash = sha256(args.expanded.read_bytes()).hexdigest()
    assert stage_result["run"] == transfer.RUN and stage_result["expandedSha256"] == source_hash
    return {"sourceSelection": earlier, "expandedEvidence": source_hash,
            "expandedResult": sha256(args.expanded_result.read_bytes()).hexdigest(),
            "pairedScreen": sha256(args.screen.read_bytes()).hexdigest()}


def capture_trial(args, offered, prior, bindings):
    for tool in range(3, 7):
        assert [parse(tool, strict, malformed, 1) for strict in (False, True) for malformed in (False, True)] == [0, 0, 0, 1]
    domain = namespace(args.split)
    capture = partial(experiment.capture, namespace=domain, paired_calibration=True)
    with (persistent_http_tool(publication=PUBLICATION, endpoint=PATH, provider=partial(provider, "openapi", split=args.split)) as http,
          grouped.mcp_tool(__file__, arguments=("--split", args.split), structured=True) as mcp):
        calls = {"openapi": lambda request: http({"envelope": request}),
                 "mcp": lambda request: mcp({"checkpoint": {"envelope": request}})}
        tape = paired.capture(calls, domain)
        posterior, reset, audit = fitted(tape, domain, offered, prior)
        evidence = grouped.seal(tape)
        rows = holdout.read_pending(calls, capture, namespace=domain, tools=TOOLS)
        numeric = numeric_forecasts(rows, offered, posterior, reset)
        memory = RevisionMemory(offered[CANDIDATE], posterior)
        forecasts, seal, correction = holdout.qwen_readout(rows, None, numeric, capture, calls, args,
                                                            estimator=CANDIDATE, run=RUN, memory=memory,
                                                            row_address=address, revision_evidence_seal=evidence)
    return {"run": RUN, "split": args.split, "namespace": domain, "release": args.release, "device": args.device,
            "weightsSha256": sha256(args.weights.read_bytes()).hexdigest(), "selected": CANDIDATE,
            "selectionSha256": grouped.seal(bindings), "inputBindings": bindings, "pairedEvidence": tape,
            "pairedEvidenceSeal": evidence, "pairedAudit": audit, "rows": rows, "forecasts": forecasts,
            "forecastSeal": seal, "memory": correction, "physicalCalls": audit["verifiedCalls"] + 7 * len(rows) + 64}


def audit_trial(tape, offered, prior, bindings):
    domain = namespace(tape["split"])
    assert tape["namespace"] == domain and tape["inputBindings"] == bindings
    evidence = grouped.seal(tape["pairedEvidence"])
    assert evidence == tape["pairedEvidenceSeal"]
    posterior, reset, audit = fitted(tape["pairedEvidence"], domain, offered, prior)
    assert audit == tape["pairedAudit"]
    replay = holdout.verify_trials(tape, domain, TOOLS, calibration_calls=audit["verifiedCalls"], revision_evidence_seal=evidence)
    numeric = numeric_forecasts(tape["rows"], offered, posterior, reset)
    for predicted, archived in zip(numeric, tape["forecasts"], strict=True):
        assert set(archived) == predicted.keys() | {"qwenJoint"}
        assert all(abs(value - archived[name]) <= 1e-8 for name, value in predicted.items())
    truth, _ = support.confirm_outcomes(tape, domain, {holdout.PLANNER: numeric}, None)
    return truth, replay


def compare_devices(tapes, *, seal, inspect_tape):
    by_device = {device: {tape["split"]: tape for tape in tapes if tape["device"] == device}
                 for device in ("cpu", "cuda")}
    assert len(tapes) == 4 and all(set(splits) == set(retest.SPLITS) for splits in by_device.values())
    scores = {device: retest.score_splits(list(splits.values()), CANDIDATE, seal, run=RUN, tool_names=TOOLS,
                                          inspect_tape=inspect_tape) for device, splits in by_device.items()}
    cross_device = {}
    for split in retest.SPLITS:
        cpu, cuda = (by_device[device][split] for device in ("cpu", "cuda"))
        bound_fields = ("release", "selected", "weightsSha256", "selectionSha256", "pairedEvidenceSeal", "pairedEvidence", "rows")
        delta = max(abs(first["qwenJoint"] - second["qwenJoint"])
                    for first, second in zip(cpu["forecasts"], cuda["forecasts"], strict=True))
        cross_device[split] = {"sameSignedEvidenceAndRelease": all(cpu[field] == cuda[field] for field in bound_fields),
                               "maximumQwenProbabilityDifference": delta}
    replicated = (scores["cpu"]["gates"] == scores["cuda"]["gates"]
                  and all(data["sameSignedEvidenceAndRelease"] and data["maximumQwenProbabilityDifference"] <= .002
                          for data in cross_device.values()))
    return {"run": RUN, "candidate": CANDIDATE, "selectionSha256": seal, "byDevice": scores, "crossDevice": cross_device,
            "replicated": replicated, "accepted": replicated and all(score["accepted"] for score in scores.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--split", choices=retest.SPLITS)
    parser.add_argument("--audit", type=Path, action="append")
    parser.add_argument("--compare-devices", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--expanded", type=Path)
    parser.add_argument("--expanded-result", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--release")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp", split=args.split), name="Held document validation witness", structured=True,
                      payload_model=Checkpoint)
    else:
        if not all((args.selection, args.history, args.source, args.expanded, args.expanded_result, args.screen)) or args.batch < 1:
            parser.error("Supply the registered source training and paired-evidence screen")
        bindings = binding(args)
        source = experiment.calibration_source(args.source)
        offered, prior, _, _ = transfer.models(stage.load_archive(args.history), stage.load_archive(args.expanded), source)
        if args.audit:
            tapes = [stage.load_archive(path) for path in args.audit]
            seal = grouped.seal(bindings)
            inspect_tape = partial(audit_trial, offered=offered, prior=prior, bindings=bindings)
            if args.compare_devices:
                result = compare_devices(tapes, seal=seal, inspect_tape=inspect_tape)
            else:
                result = retest.score_splits(tapes, CANDIDATE, seal, run=RUN, tool_names=TOOLS, inspect_tape=inspect_tape)
            print(json.dumps(result, sort_keys=True, indent=2))
        else:
            if not all((args.split, args.checkpoint, args.weights, args.release)):
                parser.error("Physical trials require a split, checkpoint, weights, and release")
            result = capture_trial(args, offered, prior, bindings)
            with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
                handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
