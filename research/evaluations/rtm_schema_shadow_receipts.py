"""Adversarial paired capture against durable, live OpenAPI and MCP providers."""

import argparse
from contextlib import ExitStack, closing
from datetime import timedelta
from io import BytesIO
import json
from pathlib import Path
import secrets
import sqlite3
from tempfile import TemporaryDirectory

from rtm_service.shadow import EXTERNAL_DISPATCH_COMPARISON, RECEIPT_DISPATCH_COMPARISON, export, now_utc, stamp
from rtm_service.versioned_execution import request_identity
from rtm_field_attestation import COHORT_SCHEMA, admit
from rtm_field_attestation_fixture import digest, dump, signatures_for
from rtm_field_readiness_fixture import POLICY
from rtm_field_readiness import evaluate
from rtm_schema_dual_instruments import API, HELD_PROFILES, ScopeTrial, declaration
from rtm_schema_release import serve
from rtm_schema_versioned_execution import (VersionedCaptureTrial, attempt_id, count, initialize, mcp_provider,
                                            openapi_provider, provider_journal, select_profile)
from rtm_schema_versioned_load import exercise_versioned_load
from test_rtm_service import Client


def submit_label(observer, scope, event, receipt, *, bind):
    report = {key: receipt[key] for key in ("status", "policy_version", "outcome")}
    report.update(event=event, outcome_at=stamp(now_utc()))
    path = f"{API}/{scope}/shadow-outcome"
    if bind:
        assert observer.request("POST", path, report)[0] == 422
        report["receipt"] = receipt
    return path, report


def run_trial(root, checkpoint, weights, release_commit, comparison, *, load_seconds=None, window_seconds=None):
    strict = comparison == RECEIPT_DISPATCH_COMPARISON
    providers = {"http": openapi_provider, "mcp": mcp_provider}
    paths = {name: root / f"{name}.sqlite3" for name in providers}
    for path in paths.values():
        initialize(path)
        select_profile(path, 0, HELD_PROFILES[1])
    capture = VersionedCaptureTrial(root, release_commit, providers, external_reference=digest(b"fixture-reference/1"),
                                    comparison=comparison)
    tokens = tuple(secrets.token_hex(32) for _ in range(2))
    for name, token in zip(("viewer", "executor"), tokens, strict=True):
        path = root / name
        path.write_text(token)
        path.chmod(0o600)
    manifest, database = root / "manifest.json", root / "ledger.sqlite3"
    common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
              "--versioned-execution-scope", "http", "--versioned-execution-scope", "mcp", "--shadow-config", str(capture.config))
    pairs, controls, rejected, receipts = [], {}, {}, []
    trials_per_scope = 8 if strict else 2
    load = None
    with ExitStack() as stack:
        provider_modes = {name: stack.enter_context(provider_journal(path, load_seconds is not None))
                          for name, path in paths.items()}
        provider_settings = {"http": {}, "mcp": {"provider_wal": load_seconds is not None}}
        live = {name: stack.enter_context(provider(paths[name], evidence_scope=name, **provider_settings[name]))
                for name, provider in providers.items()}
        declarations = {name: declaration(name, transport[0], 0, HELD_PROFILES, controlled=not strict)
                        for name, transport in live.items()}
        if strict:
            for case, _, _ in declarations.values():
                case.update(bind_policy_version=True, require_execution_receipts=True)
        manifest.write_bytes(dump({"scopes": [case[0] for case in declarations.values()]}))
        process, viewer, writer = stack.enter_context(serve(root, common, database, *tokens, startup_timeout=150))
        for name, (tool, snapshot, execute, _) in live.items():
            _, rows, payloads = declarations[name]
            chosen = [next(i for i, row in enumerate(rows) if row["bad"] == bad) for bad in (0, 1)]
            query, wrong = ({"payload": payloads[i], "context": {}, "schema_sha256": tool[0].digest} for i in chosen)
            policy = snapshot(query)["policy_version"]
            assert policy == snapshot(wrong)["policy_version"]
            predictor = Client(writer.port, capture.predictor)
            observer = Client(writer.port, capture.observer)
            for index in range(trials_per_scope):
                kind = "other-payload" if index == 0 else "changed-policy" if strict and index == 1 else "matching"
                event = attempt_id(name, kind, index)
                with capture.register.open("ab") as stream:
                    stream.write(dump({"scope": name, "event": event, "eligible_at": stamp(now_utc())}) + b"\n")
                forecast = {"event": event, "forecast": query, "policy_version": policy, "reference_policy_version": policy,
                            "reference_ppm": 250_000, "reference_sha256": capture.external_reference}
                status, decision = predictor.request("POST", f"{API}/{name}/shadow-forecast", forecast)
                assert status == 200 and decision["decision"]["attempt"] == event, (status, decision)
                assert writer.request("POST", f"{API}/{name}/shadow-dispatch", {"event": event, "policy_version": policy}) == (201, {"granted": True})
                if kind == "changed-policy":
                    select_profile(paths[name], 0, HELD_PROFILES[1])
                    result = execute(query, policy, event)
                    assert result["status"] == "policy_changed" and count(paths[name], event) == 0
                    policy = result["policy_version"]
                    report = {"event": event, "status": "policy_changed", "policy_version": policy, "outcome_at": stamp(now_utc())}
                    assert observer.request("POST", f"{API}/{name}/shadow-outcome", report) == (201, {"replayed": False})
                    continue
                receipt = execute(wrong if kind == "other-payload" else query, policy, event)
                assert receipt["scope"] == name and receipt["status"] == "completed", receipt
                receipts.append(receipt)
                if kind == "matching":
                    pairs.append((name, event, receipt))
                    continue  # The tool committed. Drop this response at the observer boundary.
                assert receipt["outcome"] == 1 and receipt["request_sha256"] != request_identity(query["payload"], {})
                route, report = submit_label(observer, name, event, receipt, bind=strict)
                status, response = observer.request("POST", route, report)
                controls[name] = status
                assert status == (409 if strict else 201), response
                if strict:
                    assert response["error"] == "shadow_execution_receipt_conflict", response
        if load_seconds is not None:
            capture.trials = len(providers) * trials_per_scope
            arms = {name: ScopeTrial(viewer, writer, tool, declarations[name], independent=True,
                                     prepare=lambda kind, profile, path=paths[name]: select_profile(path, kind, profile))
                    for name, (tool, _, _, _) in live.items()}
            selected = {name: next(i for i, row in enumerate(arm.rows) if row["bad"] == 1) for name, arm in arms.items()}
            load = exercise_versioned_load(arms, {name: (paths[name], tool) for name, tool in live.items()}, capture,
                                           select_profile=select_profile, count=count, duration=load_seconds,
                                           window_seconds=window_seconds, selected=selected)
            with closing(sqlite3.connect(root / "shadow.sqlite3")) as db:
                capture_mode = db.execute("PRAGMA journal_mode").fetchone()[0]
            assert capture_mode == "wal" and all(mode == "wal" for mode in provider_modes.values())
            load["storage"] = {"rtm": capture_mode, "providers": provider_modes, "sqlite": sqlite3.sqlite_version}
        process.kill()
        assert process.wait(timeout=20) < 0

    with ExitStack() as stack:
        _, _, writer = stack.enter_context(serve(root, common, database, *tokens, startup_timeout=150))
        observer = Client(writer.port, capture.observer)
        lookups = {name: stack.enter_context(provider(paths[name], evidence_scope=name, **provider_settings[name]))[3]
                   for name, provider in providers.items()}
        for name, event, expected in pairs:
            receipt = lookups[name](event)
            assert receipt == expected and receipt["outcome"] == 0 and count(paths[name], event) == 1
            assert writer.request("POST", f"{API}/{name}/shadow-dispatch", {"event": event, "policy_version": receipt["policy_version"]}) == (200, {"granted": False})
            route, report = submit_label(observer, name, event, receipt, bind=strict)
            if strict and name not in rejected:
                wrong_receipts = {"scope": "other", "attempt": "a"*64, "outcome": 1, "policy_version": "other-policy",
                                  "request_sha256": request_identity(declarations[name][2][0], {"changed": True})}
                for key, value in wrong_receipts.items():
                    invalid = {**report, "receipt": {**receipt, key: value}}
                    assert observer.request("POST", route, invalid)[0] == 409, key
                rejected[name] = sorted(wrong_receipts)
            assert observer.request("POST", route, report) == (201, {"replayed": False})
            assert observer.request("POST", route, report) == (200, {"replayed": True})
            if strict:
                assert observer.request("POST", route, {**report, "receipt": {**receipt, "request_sha256": "a"*64}})[0] == 409

    path = root / "traces.jsonl"
    metadata = dump(export(root / "shadow.sqlite3", path))
    traces, roster, policy = path.read_bytes(), capture.register.read_bytes(), dump(POLICY)
    metrics = evaluate(BytesIO(traces), POLICY)
    extra_completed = sum(outcomes["completed"] for outcomes in load["outcomes"].values()) if load else 0
    extra_conflicts = sum(outcomes.get("policy_changed", 0) for outcomes in load["outcomes"].values()) if load else 0
    assert metrics["cases"] == 2 * trials_per_scope + extra_completed + extra_conflicts, metrics
    assert metrics["labeled"] == (12 if strict else 4) + extra_completed, metrics
    if strict:
        assert metrics["executionResponses"] == {"completed": 12 + extra_completed, "pending": 2,
                                                  "policy_changed": 2 + extra_conflicts}, metrics
    capture_bytes = (root / "shadow.sqlite3").read_bytes()
    for receipt in receipts:
        for field in ("policy_version", "request_sha256", "attempt"):
            assert receipt[field].encode() not in traces
            assert receipt[field].encode() not in capture_bytes
    now = now_utc()
    approval = {"schema": COHORT_SCHEMA, "capture_sha256": digest(metadata), "cohort_sha256": digest(roster),
                "policy_sha256": digest(policy), "approved_at": stamp(now - timedelta(seconds=1)),
                "expires_at": stamp(now + timedelta(minutes=1))}
    deployment = {field: capture.metadata[field] for field in ("capture", "comparison", "release_commit", "reference_sha256")}
    deployment["policy_sha256"] = digest(policy)
    signed = signatures_for(capture.metadata["capture"], {"main": approval})
    admitted = admit(BytesIO(traces), policy, metadata, dump(approval), signed["envelopes"]["main"], deployment,
                     (signed["owner"], signed["reviewer"]), now, cohort=BytesIO(roster), pseudonym_key=capture.key)
    assert admitted["cohortVerified"] and admitted["signedReviewVerified"] and admitted["enrolled"] == metrics["cases"]
    assert not admitted["passedAttestedFieldGate"]
    return {"releaseCommit": release_commit, "comparison": comparison, "cohortCases": metrics["cases"],
            "labeled": metrics["labeled"], "executionResponses": metrics["executionResponses"],
            "wrongPayloadResponse": controls, "mismatchedReceiptFieldsRejected": rejected,
            "confirmedOnceAfterProviderAndServiceRestart": len(pairs), "signedCohortVerified": True,
            "rawReceiptIdentifiersInCapture": False, "approvedCustomerCases": 0, "fieldEligible": False,
            **({"load": load} if load else {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--comparison", choices=(EXTERNAL_DISPATCH_COMPARISON, RECEIPT_DISPATCH_COMPARISON),
                        default=RECEIPT_DISPATCH_COMPARISON)
    parser.add_argument("--load-seconds", type=int)
    parser.add_argument("--load-window-seconds", type=int)
    args = parser.parse_args()
    if args.load_seconds is not None and (args.comparison != RECEIPT_DISPATCH_COMPARISON
            or args.load_window_seconds is None or not 1 <= args.load_window_seconds <= args.load_seconds <= 900
            or args.load_seconds % args.load_window_seconds):
        parser.error("Use the receipt comparison with one or more complete load windows of up to 900 seconds total.")
    if args.load_seconds is None and args.load_window_seconds is not None:
        parser.error("A load window requires a duration.")
    with TemporaryDirectory(prefix="rtm-shadow-receipts-") as directory:
        result = run_trial(Path(directory), args.checkpoint, args.weights, args.release_commit, args.comparison,
                           load_seconds=args.load_seconds, window_seconds=args.load_window_seconds)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
