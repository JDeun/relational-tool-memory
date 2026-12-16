"""Replay approved parser witnesses through the deployed schema journal and Qwen API."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from statistics import mean
from subprocess import check_output
from tempfile import TemporaryDirectory
from time import perf_counter

import rtm_active_approval_structure as experiment
import rtm_clean_input_admission as geometry
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_paired_revision_held_forecast as held
import rtm_parser_paired_revision as paired
import rtm_signed_stage_cause_diagnostic as signed
from pydantic import BaseModel
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_schema_release import API, serve

from rtm_model.revision_evidence import APPROVAL, PARSER, digest, revision_read_identity
from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import Ledger, canonical
from rtm_service.versioned_execution import request_identity, stage_signature_payload

RUN = 666
FIXTURE = "rtm/666/product-parity"
BEFORE = "parser-before-v1"
AFTER = "parser-current-v1"
PATH = "/v1/revision/preview"
GROUPS = {"openapi": 0, "mcp": 6}
STAGE_KEYS = {name: signed.signer(name, FIXTURE) for name in GROUPS}


def object_field(name, field):
    return {"type": "object", "properties": {name: field}, "required": [name], "additionalProperties": False}


PROFILE = {"type": "integer", "minimum": 0, "maximum": 3}
SCHEMAS = {"openapi": object_field("profile", PROFILE),
           "mcp": object_field("entry", object_field("profile", PROFILE))}


class Request(BaseModel):
    scope: str
    plan: str
    episode: int
    lane: int
    epoch: str
    version: str
    nonce: str
    target: int | None
    profiles: list[int]


class Envelope(BaseModel):
    request: Request


PUBLICATION = {"openapi": "3.1.0", "info": {"title": "Product parser witness", "version": "1"},
               "paths": {PATH: {"post": {"requestBody": {"content": {"application/json": {
                   "schema": Envelope.model_json_schema()}}}}}}}


def instance(scope, episode):
    return digest([FIXTURE, scope, episode])


def profile_point(source, profile):
    return {"payload": {"entry": {"profile": profile}} if source == "mcp" else {"profile": profile}, "context": {}}


def outcome_signature_payload(plan, receipt):
    return canonical(["rtm/paired-product-outcome/1", plan, receipt]).encode()


def complete_outcome(request, policy, key, point, *, parse=held.parse, seal=None):
    target, episode = request["target"], request["episode"]
    assert request["epoch"] == "outcome" and request["lane"] == 0 and not request["profiles"]
    route = routes.resolve_route(policy, target)
    receipt = {"attempt": request["nonce"], "policy_version": request["version"], "scope": request["scope"],
               "request_sha256": request_identity(**point), "status": "completed",
               "outcome": parse(policy.tool, bool(policy.parsers[route] & (1 << target)), True, episode * 256 + target)}
    plan = request["plan"] if seal is None else digest([request["plan"], seal])
    return {"receipt": receipt, "signature": key.sign(outcome_signature_payload(plan, receipt)).hex()}


def provider(source, request):
    episode, lane, target = (request[field] for field in ("episode", "lane", "target"))
    domain = held.namespace("a")
    if target is None:
        policy = paired.policy(episode, request["epoch"], domain)
        assert episode // paired.PER_SCOPE == GROUPS[source]
    else:
        policy = experiment.world(episode, namespace=domain)
        assert policy.query == target and experiment.coordinates(episode)[0] == GROUPS[source]
    assert request["scope"] == f"parser-{source}" and lane in (0, 1)
    assert request["version"] == (BEFORE if request["epoch"] == "before" else AFTER)
    if request["epoch"] == "outcome":
        return complete_outcome(request, policy, STAGE_KEYS[source], profile_point(source, target))
    return stage_packet(source, request, policy, STAGE_KEYS[source], FIXTURE)


def stage_packet(source, request, policy, key, fixture, *, parse=held.parse):
    episode, lane, target = (request[field] for field in ("episode", "lane", "target"))
    bits = [int(not geometry.admission(bool(policy.gate & (1 << point)))) for point in range(4)]
    stages = list(zip(APPROVAL, bits, strict=True))
    if target is not None:
        stages.append(("dispatch", routes.resolve_route(policy, target)))
    for point in request["profiles"]:
        strict = bool(policy.parsers[lane] & (1 << point))
        stages.append((PARSER[point], parse(policy.tool, strict, True, episode * 256 + point)))
    policy_instance = digest([fixture, request["scope"], episode])
    proof = revision_read_identity(request["plan"], request["version"], policy_instance, request["nonce"], lane, target)
    receipt = {"attempt": digest([fixture, source, proof]), "policy_version": request["version"],
               "scope": request["scope"], "request_sha256": proof, "status": "completed", "outcome": 0}
    packet = {"point": lane, "receipt": receipt, "policy_instance_sha256": policy_instance,
              "executed_steps": [stage for stage, _ in stages],
              "executed_transitions": [[stage, old, value] for (stage, value), old in zip(
                  stages, [0, *(value for _, value in stages[:-1])], strict=True)]}
    packet["signature"] = key.sign(stage_signature_payload(packet, request["plan"])).hex()
    return packet


def scopes(weights_digest):
    keys = {source: key.public_key().public_bytes_raw().hex() for source, key in STAGE_KEYS.items()}
    for name, schema in SCHEMAS.items():
        points = [profile_point(name, p) for p in range(4)]
        yield {"name": f"parser-{name}", "schema": schema, "points": points, "compound": False,
               "bind_policy_version": True, "require_execution_receipts": True,
               "paired_revision": {"weights_sha256": weights_digest, "points": [0, 1, 2, 3], "providers": keys}}


def post_event(client, meta, event):
    return client.request("POST", f"{API}/{meta['name']}/events", event)


def get_forecast(client, meta, query):
    status, result = client.request("POST", f"{API}/{meta['name']}/revision-memory-comparison", query)
    assert status == 200, (status, result)
    return result


def event(meta, schema, name, revision, version, kind, **values):
    return {"event_id": name, "expected_revision": revision, "schema_sha256": schema.digest, "type": kind,
            "policy_version": version, "source": meta["source"], **values}


def read_packets(meta, call, episode, nonce, epoch, profiles, target=None):
    return [call({"scope": meta["name"], "plan": meta["plan"], "episode": episode, "nonce": nonce,
                  "epoch": epoch, "version": BEFORE if epoch == "before" else AFTER,
                  "lane": lane, "profiles": list(profiles[lane]), "target": target}) for lane in (0, 1)]


def active_pair(meta, schema, call, identity, revision, episode, replaces=None):
    profiles = (range(4), range(4))
    return event(meta, schema, identity, revision, AFTER, "record_revision_pair", instance=instance(meta["name"], episode),
                 replaces=replaces, before=read_packets(meta, call, episode, identity, "before", profiles),
                 after=read_packets(meta, call, episode, identity, "after", profiles))


def forecast_query(meta, schema, call, row):
    episode, target = row["episode"], row["query"]
    attempt = digest([FIXTURE, meta["name"], "forecast", episode])
    states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
    profiles = [[p for p in range(4) if known & (1 << p)] for _, known, _ in states]
    target_payload = meta["points"][target]
    return {"attempt": attempt, "instance": instance(meta["name"], episode), "source": meta["source"],
            "policy_version": AFTER, "forecast": {**target_payload, "schema_sha256": schema.digest},
            "current": read_packets(meta, call, episode, attempt, "current", profiles, target)}


def scenario(read, execute, meta, call, tape, *, prepare_load=False):
    schema = ToolSchema(meta["schema"])
    root = f"{API}/{meta['name']}"
    status, approval = execute.request("GET", root + "/revision-evidence-plan")
    assert status == 200 and read.request("GET", root + "/revision-evidence-plan")[0] == 401
    assert approval["profiles"] == [request_identity(p["payload"], p["context"]) for p in meta["points"]]
    meta["plan"] = approval["plan_sha256"]
    group = GROUPS[meta["source"]]
    samples = [(row, model) for row, model in zip(tape["rows"], tape["forecasts"], strict=True)
               if experiment.coordinates(row["episode"])[0] == group][:4]
    queries = [forecast_query(meta, schema, call, row) for row, _ in samples]
    for i, version in enumerate((BEFORE, AFTER)):
        assert post_event(execute, meta, event(meta, schema, f"epoch-{i}", i, version, "policy_epoch"))[0] == 201
    assert get_forecast(execute, meta, queries[0])["status"] == "abstained"
    episodes = range(group * paired.PER_SCOPE, (group + 1) * paired.PER_SCOPE)
    packets = [active_pair(meta, schema, call, f"pair-{i}", 2 + i, ep) for i, ep in enumerate(episodes)]
    wrong = packets[0] | {"before": packets[1]["before"]}
    assert post_event(execute, meta, wrong)[1]["error"] == "revision_receipt_conflict"
    assert post_event(execute, meta, packets[0] | {"before": packets[0]["after"]})[1]["error"] == "revision_receipt_conflict"
    for pair in packets:
        assert post_event(execute, meta, pair)[0] == 201
    assert post_event(execute, meta, packets[0]) == (200, {"revision": 3, "replayed": True})
    deltas, latencies = [], []
    first_results = []
    for query, (_, predicted) in zip(queries, samples, strict=True):
        start = perf_counter()
        result = get_forecast(execute, meta, query)
        latencies.append(perf_counter() - start)
        assert result["revision"] == 10 and result["status"] == "predicted"
        probabilities = result["probabilities"]
        assert abs(probabilities["reference"] - predicted["sameHistoryDirect"]) <= 1e-10
        assert abs(probabilities["structural"] - predicted["inferredDirect"]) <= 1e-10
        deltas.append(abs(probabilities["learned"] - predicted["qwenJoint"]))
        first_results.append(result)
    assert max(deltas) <= .002
    assert get_forecast(execute, meta, queries[0] | {"policy_version": BEFORE})["status"] == "abstained"
    instance_id = packets[0]["instance"]
    retract = event(meta, schema, "retract-a", 10, AFTER, "retract_revision_pair", instance=instance_id, replaces="pair-0")
    with ThreadPoolExecutor(max_workers=2) as workers:
        attempts = tuple(workers.map(lambda item: post_event(execute, meta, item), (retract, retract | {"event_id": "retract-b"})))
    assert sorted(status for status, _ in attempts) == [201, 409]
    winner = "retract-a" if attempts[0][0] == 201 else "retract-b"
    assert get_forecast(execute, meta, queries[0])["status"] == "abstained"
    replacement = active_pair(meta, schema, call, "replacement", 11, episodes.start, replaces=winner)
    assert post_event(execute, meta, replacement | {"after": packets[0]["after"]})[1]["error"] == "revision_receipt_conflict"
    assert post_event(execute, meta, replacement)[0] == 201
    restored = get_forecast(execute, meta, queries[0])
    assert restored == first_results[0] | {"revision": 12}
    report = {"query": queries[0], "restored": restored, "receiptEvent": packets[0],
              "maxModelDifference": max(deltas), "meanSeconds": mean(latencies), "forecasts": len(queries)}
    if prepare_load:
        from rtm_product_revision_load import prepare_scope

        report.update(prepare_scope(execute, meta, schema, call, samples[0][0], queries, first_results))
    return report


def evaluate(args):
    with TemporaryDirectory(prefix="rtm-product-revision-") as temp:
        workspace = Path(temp)
        weights_digest = sha256(args.revision_weights.read_bytes()).hexdigest()
        manifests = list(scopes(weights_digest))
        if args.reuse_prefix:
            for meta in manifests:
                meta["paired_revision"]["reuse_prefix"] = True
        manifest = workspace / "scopes.json"
        manifest.write_text(json.dumps({"scopes": manifests}, sort_keys=True))
        model_args = ["--schema-manifest", str(manifest), "--checkpoint", str(args.checkpoint),
                      "--memory-weights", str(args.weights), "--revision-memory-weights", str(args.revision_weights)]
        common = model_args + [value for meta in manifests for value in ("--versioned-execution-scope", meta["name"])]
        viewer, token = token_hex(24), token_hex(24)
        (workspace / "viewer").write_text(viewer)
        (workspace / "executor").write_text(token)
        database = workspace / "evidence.sqlite"
        tape = stage.load_archive(args.tape)
        assert tape["run"] == held.RUN and tape["split"] == "a"
        with (persistent_http_tool(publication=PUBLICATION, endpoint=PATH, provider=partial(provider, "openapi")) as http,
              grouped.mcp_tool(__file__, arguments=(), structured=True) as mcp,
              serve(workspace, common, database, viewer, token, startup_timeout=120) as (process, read, execute)):
            calls = {"openapi": http, "mcp": mcp}
            payloads = {}
            for meta, source in zip(manifests, GROUPS, strict=True):
                meta["source"] = source
                payloads[source] = scenario(read, execute, meta, lambda request, call=calls[source]: call({"request": request}), tape,
                                            prepare_load=args.mixed_seconds is not None)
            first, other = (payloads[key]["receiptEvent"] for key in ("openapi", "mcp"))
            revision = payloads["openapi"]["restored"]["revision"]
            foreign = first | {"event_id": "foreign-scope", "expected_revision": revision, "replaces": "replacement",
                               "before": other["before"]}
            assert post_event(execute, manifests[0], foreign)[1]["error"] == "revision_receipt_conflict"
            load = None
            if args.mixed_seconds is not None:
                from rtm_product_revision_load import mixed_load

                load = mixed_load(execute, payloads, args.mixed_seconds)
            process.kill()
            process.wait(timeout=15)
        backup = workspace / "restored.sqlite"
        Ledger(database).backup(backup)
        for path in (database, backup):
            with serve(workspace, common, path, viewer, token, startup_timeout=120) as (_process, _read, execute):
                for meta in manifests:
                    result = payloads[meta["source"]]
                    assert get_forecast(execute, meta, result["query"]) == result["restored"]
                    if load is not None:
                        route, query, expected = result["ordinary"]
                        assert execute.request("POST", route, query) == (200, expected)
        audit = [sys.executable, "-m", "rtm_service", "audit-schema", "--db", str(backup), *model_args]
        audited = json.loads(check_output(audit, text=True))
        report = {"run": 668 if args.reuse_prefix else RUN, "release": args.release, "bundleSha256": weights_digest,
                  "tapeSeal": tape["forecastSeal"],
                  "restoredAndAudited": audited, "forceTerminated": True, "auditedBackup": True,
                  "scopes": {key: {name: value for name, value in data.items() if name in
                                   ("maxModelDifference", "meanSeconds", "forecasts")}
                             for key, data in payloads.items()}}
        if load is not None:
            original_audit = audit.copy()
            original_audit[original_audit.index("--db") + 1] = str(database)
            assert json.loads(check_output(original_audit, text=True)) == audited
            report.update(mixedLoad=load, auditedOriginal=True)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--revision-weights", type=Path)
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--mixed-seconds", type=int)
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Signed parser version witness", structured=True, payload_model=Envelope)
    else:
        if not all((args.checkpoint, args.weights, args.revision_weights, args.tape, args.release)):
            parser.error("Supply the frozen model, accepted tape, and product release")
        if args.mixed_seconds is not None and (not args.reuse_prefix or args.mixed_seconds < 3 or args.mixed_seconds % 3):
            parser.error("Mixed load requires prefix reuse and a positive duration divisible by three")
        report = evaluate(args)
        print(json.dumps(report, sort_keys=True, indent=2))
        if args.mixed_seconds is not None and not report["mixedLoad"]["passed"]:
            sys.exit(1)
