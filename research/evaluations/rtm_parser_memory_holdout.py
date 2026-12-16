"""Apply a frozen learned parser memory to signed calls from held tools."""

import argparse
import gzip
import json
import struct
import sys
from decimal import Context, Decimal, Inexact
from email.errors import MessageDefect
from email.parser import BytesHeaderParser
from email.policy import default
from functools import partial
from hashlib import sha256
from ipaddress import ip_network
from pathlib import Path

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_approval_coverage as coverage
import rtm_grouped_memory_training as grouped
import rtm_inferred_parser_support as inferred
import rtm_joint_parser_qwen as qwen
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import torch
from pydantic import BaseModel, ConfigDict
from rtm_approval_support_audit import verified_parser
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 648
NAMESPACE = "rtm/648/frozen-memory-held-parsers"
PATH = "/v1/inspect-envelope"
PLANNER = coverage.FIXED
TOOLS = ("email-headers", "ip-network", "decimal-scale", "binary-frame")
PRIMARY = ("inferredDirect", "sameHistoryDirect", "resetDirect", "uniform")


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    envelope: experiment.Request


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    checkpoint: Envelope


PUBLICATION = {"openapi": "3.1.0", "info": {"title": "Document intake witness", "version": "1"},
               "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
                   "schema": Envelope.model_json_schema()}}}}}}}


def parse(tool, strict, malformed, sequence):
    if tool < 3:
        return local.parse(tool, strict, malformed, sequence)
    name = TOOLS[tool - 3]
    try:
        match name:
            case "email-headers":
                data = f"Subject: batch-{sequence}\n".encode() + (b"orphan\n" if malformed else b"") + b"\n"
                BytesHeaderParser(policy=default.clone(raise_on_defect=strict)).parsebytes(data)
            case "ip-network":
                ip_network(f"10.{sequence % 256}.0.{int(malformed)}/24", strict=strict)
            case "decimal-scale":
                value = Decimal(f"{sequence}.00{int(malformed)}")
                Context(prec=18, traps=[Inexact] if strict else []).quantize(value, Decimal(".01"))
            case "binary-frame":
                data = struct.pack(">I", sequence) + (b"x" if malformed else b"")
                (struct.unpack if strict else struct.unpack_from)(">I", data)
    except (MessageDefect, ValueError, Inexact, struct.error):
        return 1
    return 0


def provider(role, *, envelope=None, checkpoint=None):
    request = envelope if role == "openapi" else checkpoint["envelope"]
    return experiment.provider(role, namespace=NAMESPACE, parser_executor=parse,
                               calibration_strategies=(PLANNER,), **request)


def scoped_models(observed, source, offered, prior):
    fitted, _ = support.fit(observed, source)
    for scope, observations in observed[PLANNER].items():
        for name, models in offered.items():
            posterior = support.posterior(models, prior, dict(enumerate(observations)))
            for route, ready in enumerate(fitted[PLANNER][scope]):
                ready[name] = np.einsum("h,hgm->gm", posterior, models[route])
    return fitted


def read_pending(calls, capture, *, namespace=NAMESPACE, tools=TOOLS):
    case_world = partial(experiment.world, namespace=namespace)
    rows = []
    for episode in range(experiment.CALIBRATION_CASES, experiment.END):
        row = local.prefix(calls, episode, case_world=case_world, capture_case=capture, role_for=experiment.transport)
        row["tool"] = tools[case_world(episode).tool - 3]
        rows.append(row)
    return rows


def frozen_evidence(rows):
    return [{key: value for key, value in row.items() if key not in ("actual", "replayedPreview")} for row in rows]


def numeric_forecasts(rows, fitted):
    return [support.forecast(row, row["preview"], fitted[PLANNER][row["effective"]["request"]["scope_id"]])
            for row in rows]


def forecast_seal(rows, forecasts, revision_evidence_seal=None):
    proof = {"evidence": frozen_evidence(rows), "forecasts": forecasts}
    if revision_evidence_seal is not None:
        proof["revisionEvidenceSeal"] = revision_evidence_seal
    return grouped.seal(proof)


@torch.inference_mode()
def qwen_readout(rows, fitted, numeric, capture, calls, args, *, estimator=inferred.ESTIMATOR, run=RUN,
                 memory=None, row_address=qwen.row_address, revision_evidence_seal=None):
    device = torch.device(args.device)
    if memory is None:
        memory = qwen.JointParserMemory(fitted[PLANNER], estimator)
    memory = memory.to(device)
    model = qwen.PersistentRTM.load(args.checkpoint, args.weights, scope=f"r{run}-held-parser", threads=4,
                                   warmup=False).to(device)
    bridge = qwen.expanded_bridge(model.bridge)
    original = qwen.general_logits(model, device)
    anchors = qwen.calibration_anchors(model, device, args.batch)
    reader = qwen.ReusedPrompts(model, device)
    observed = torch.tensor([row_address(row, memory, (row["preview"],)) for row in rows], device=device)

    def decode(entries):
        relation = memory(entries)
        pairs = qwen.contexts(entries)
        odds = reader(model, bridge, qwen.vectors(relation, pairs[:, 1]), pairs, args.batch)
        return np.asarray(qwen.score_odds(model, odds, pairs, anchors)), relation.cpu()

    probabilities, relations = decode(observed)
    learned = np.asarray([forecast[estimator] for forecast in numeric])
    tensor_delta = float(np.max(np.abs(relations[:, 1::2].sum(-1).numpy() - learned)))
    assert tensor_delta < 1e-12
    predicted = [row | {"qwenJoint": float(value)} for row, value in zip(numeric, probabilities, strict=True)]
    seal = forecast_seal(rows, predicted, revision_evidence_seal)
    print(f"R{run} sealed {len(predicted)} forecasts before executing held outcomes: {seal}", file=sys.stderr, flush=True)

    indexes, repaired, withdrawn, outcomes = [], [], [], []
    for index, row in enumerate(rows):
        outcomes.append(local.outcome(calls, row, capture_case=capture))
        episode = row["episode"]
        if episode % 8 != (episode // 8) % 8:
            continue
        request = row["preview"]["request"]
        repeat = capture(calls, episode, "preview", request["profile"], 80, path=request["path"])
        assert repeat["request"] == request | {"sequence": 80} and repeat["values"] == row["preview"]["values"]
        indexes.append(index)
        repaired.append(row_address(row, memory, (repeat,)))
        withdrawn.append(row_address(row, memory, ()))
        row["replayedPreview"] = repeat
    assert len(indexes) == 64 and seal == forecast_seal(rows, predicted, revision_evidence_seal)
    replayed, rerun = decode(torch.tensor(repaired, device=device))
    canonical, same = decode(observed[indexes])
    removed, _ = decode(torch.tensor(withdrawn, device=device))
    for row, actual in zip(rows, outcomes, strict=True):
        row["actual"] = actual
    record = {"maximumLearnedProbabilityDelta": float(np.max(np.abs(probabilities - learned))),
              "tensorMarginalDelta": tensor_delta, "replayedIdentical": int(np.count_nonzero(replayed == canonical)),
              "withdrawalChanges": int(np.count_nonzero(np.abs(removed - canonical) >= .005)),
              "replayedRelationMatches": torch.equal(rerun, same),
              "generalLogitsUnchanged": torch.equal(original, qwen.general_logits(model, device)),
              "prefixStatesUnchanged": reader.unchanged()}
    return predicted, seal, record


def memory_replay_pass(correction):
    return (correction["maximumLearnedProbabilityDelta"] <= .02 and correction["replayedIdentical"] == 64
            and correction["withdrawalChanges"] >= 12 and all(correction[key] for key in (
                "replayedRelationMatches", "generalLogitsUnchanged", "prefixStatesUnchanged")))


def score(archive, numeric, fitted):
    rows, predicted, correction = (archive[key] for key in ("rows", "forecasts", "memory"))
    truth, _ = support.confirm_outcomes(archive, NAMESPACE, {PLANNER: numeric}, fitted)
    stats = support.summarize(rows, {PLANNER: predicted}, truth, challenger="qwenJoint")[PLANNER]
    learned = np.array([values["qwenJoint"] for values in predicted])
    direct = np.array([values["inferredDirect"] for values in predicted])
    tools = np.array([row["tool"] for row in rows])
    gain = (direct - truth)**2 - (learned - truth)**2
    stats["toolGainVsSameStructureDirect"] = {tool: float(gain[tools == tool].mean()) for tool in TOOLS}
    gates = {"sameEvidence": all(stats["pairedGains"][name]["interval"][0] > 0 for name in PRIMARY)
             and stats["pairedGains"]["inferredDirect"]["overall"] >= .005,
             "heldFamilies": all(stats["pairedGains"][name]["novel"] >= 0 for name in PRIMARY),
             "tools": all(value >= -.01 for value in stats["toolGainVsSameStructureDirect"].values()),
             "modelReplay": memory_replay_pass(correction)}
    return stats, gates


def capture_trial(calls, args, *, namespace, tools, run, build_models, estimator):
    # All arms share the same historical evidence and destination interventions.
    source = experiment.calibration_source(args.source)
    offered, prior, fit = build_models(stage.load_archive(args.history), source)
    capture = partial(experiment.capture, namespace=namespace, paired_calibration=True)
    calibration = coverage.collect(calls, source, namespace, capture, strategies=(PLANNER,))
    archive = {"run": run, "release": args.release, "namespace": namespace, "device": args.device,
               "historySha256": sha256(args.history.read_bytes()).hexdigest(),
               "sourceSha256": sha256(args.source.read_bytes()).hexdigest(),
               "weightsSha256": sha256(args.weights.read_bytes()).hexdigest(),
               "fit": fit, "calibration": calibration, "calibrationSeal": grouped.seal(calibration)}
    evidence = support.verified_calibration(archive, namespace, (PLANNER,))
    fitted = scoped_models(evidence, source, offered, prior)
    rows = read_pending(calls, capture, namespace=namespace, tools=tools)
    numeric = numeric_forecasts(rows, fitted)
    predicted, seal, correction = qwen_readout(rows, fitted, numeric, capture, calls, args, estimator=estimator, run=run)
    archive.update(rows=rows, forecasts=predicted, forecastSeal=seal, memory=correction,
                   physicalCalls=4 * len(calibration) + 7 * len(rows) + 64)
    return archive, numeric, fitted


def run(calls, args):
    archive, numeric, fitted = capture_trial(
        calls, args, namespace=NAMESPACE, tools=TOOLS, run=RUN,
        build_models=partial(inferred.candidates, same_history_direct=True), estimator=inferred.ESTIMATOR)
    summary, gates = score(archive, numeric, fitted)
    archive.update(summary=summary, gates=gates, accepted=all(gates.values()))
    return archive


def verify_trials(archive, namespace, tools, *, calibration_calls=None, revision_evidence_seal=None):
    rows, forecasts = archive["rows"], archive["forecasts"]
    assert [row["episode"] for row in rows] == list(range(experiment.CALIBRATION_CASES, experiment.END))
    assert archive["forecastSeal"] == forecast_seal(rows, forecasts, revision_evidence_seal)
    independent_replays = 0
    for row in rows:
        episode = row["episode"]
        role = experiment.transport(episode)
        group, _, _, tool = experiment.coordinates(episode)
        scope = experiment.scope(group, namespace)
        assert row["transport"] == role and row["tool"] == tools[tool - 3]
        assert row["panel"] == experiment.PANELS[group]
        entries = (*row["initial"], row["effective"], row["preview"], row["actual"])
        assert all(item["request"]["episode"] == episode and item["request"]["scope_id"] == scope
                   and item["request"]["strategy"] == "held" for item in entries)
        assert [(item["request"]["phase"], item["request"]["profile"]) for item in row["initial"]] == [
            ("initial", point) for point in range(4)]
        assert row["effective"]["request"]["phase"] == "current" and row["effective"]["request"]["profile"] == row["query"]
        assert row["preview"]["request"]["phase"] == "preview" and row["preview"]["request"]["profile"] != row["query"]
        assert row["planSeal"] == grouped.seal({"initial": row["initial"], "effective": row["effective"],
                                               "point": row["preview"]["request"]["profile"]})
        for item in entries:
            verified_parser(item, role, namespace)
        if "replayedPreview" in row:
            preview, replay = row["preview"], verified_parser(row["replayedPreview"], role, namespace)
            assert replay["request"] == preview["request"] | {"sequence": 80} and replay["values"] == preview["values"]
            assert replay["packet"]["receipt"]["attempt"] != preview["packet"]["receipt"]["attempt"]
            independent_replays += 1
    assert independent_replays == 64
    if calibration_calls is None:
        calibration_calls = 4 * len(archive["calibration"])
    assert archive["physicalCalls"] == calibration_calls + 7 * len(rows) + independent_replays
    return independent_replays


def audit_readouts(archive, history, source_path, *, namespace, tools, build_models):
    assert archive["namespace"] == namespace
    assert archive["historySha256"] == sha256(history.read_bytes()).hexdigest()
    assert archive["sourceSha256"] == sha256(source_path.read_bytes()).hexdigest()
    source = experiment.calibration_source(source_path)
    offered, prior, _ = build_models(stage.load_archive(history), source)
    evidence = support.verified_calibration(archive, namespace, (PLANNER,))
    fitted = scoped_models(evidence, source, offered, prior)
    independent_replays = verify_trials(archive, namespace, tools)
    rows, forecasts = archive["rows"], archive["forecasts"]
    numeric = numeric_forecasts(rows, fitted)
    for recovered, stored in zip(numeric, forecasts, strict=True):
        assert set(stored) == recovered.keys() | {"qwenJoint"}
        assert all(abs(value - stored[name]) <= 1e-8 for name, value in recovered.items())
    return numeric, fitted, independent_replays


def audit(archive, history, source_path):
    assert archive["run"] == RUN
    numeric, fitted, independent_replays = audit_readouts(
        archive, history, source_path, namespace=NAMESPACE, tools=TOOLS,
        build_models=partial(inferred.candidates, same_history_direct=True))
    stats, gates = score(archive, numeric, fitted)
    assert stats == archive["summary"] and gates == archive["gates"] and all(gates.values()) == archive["accepted"]
    return {"cases": len(archive["rows"]), "calls": archive["physicalCalls"], "independentReplays": independent_replays,
            "forecastSeal": archive["forecastSeal"], "gates": gates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Scheduled intake inspection", structured=True, payload_model=Checkpoint)
    elif args.audit:
        if not (args.history and args.source):
            parser.error("Audit requires the frozen history and calibration source")
        print(json.dumps(audit(stage.load_archive(args.audit), args.history, args.source), sort_keys=True))
    else:
        if not all((args.history, args.source, args.checkpoint, args.weights, args.release)) or args.batch < 1:
            parser.error("Evaluation requires history, source, checkpoint, weights, release and a positive batch size")
        with (persistent_http_tool(publication=PUBLICATION, provider=partial(provider, "openapi"), endpoint=PATH) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            archive = run({"openapi": lambda request: http({"envelope": request}),
                           "mcp": lambda request: mcp({"checkpoint": {"envelope": request}})}, args)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
            handle.write(json.dumps(archive, sort_keys=True, separators=(",", ":")).encode())
