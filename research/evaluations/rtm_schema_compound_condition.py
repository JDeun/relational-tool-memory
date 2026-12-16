"""Identify and audit two request conditions through signed physical tools."""

import argparse
import json
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from time import monotonic

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_joint_request_condition import decide, replay
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_schema_conditional_forecast import intervene
from rtm_schema_context_condition import ContextTrial
from rtm_schema_release import serve
from rtm_three_role_sustained_load import WINDOW, interrupt_append, mixed_load

from rtm_model.discovery import Evidence
from rtm_model.request_condition import (PROFILE_COUNT, RequestConditionGrid, condition_candidates, outcomes, version_space)
from rtm_service.ledger import Ledger

TRIALS = {"http": (188, "and", 2, 2, 6), "mcp": (8, "xor", 1, 2, 1)}
PAYLOAD_PATHS = {"http": ("tests", "serial"), "mcp": ("batch", "sequence")}
LEVELS = 4


def exact_checks():
    active = ("value", "request", "active")
    left, right = ("value", "request", "limit"), ("value", "context", "load")
    corners = tuple(product((0, 1), repeat=2))
    profiles = {index: index % PROFILE_COUNT for index in range(len(corners) * PROFILE_COUNT)}
    points = [{active: 1, left: x, right: y} for x, y in corners for _ in range(PROFILE_COUNT)]
    requests = [{"payload": {"active": 1, "limit": row[left]}, "context": {"load": row[right]}} for row in points]
    columns = {name: [(profile >> bit) & 1 for profile in profiles.values()] for name, bit in zip("abc", (2, 1, 0), strict=True)}
    candidates = condition_candidates(points, tuple(profiles), compound=True)
    functions = {sum((candidate.partitions[corner * PROFILE_COUNT] ^ converse) << corner for corner in range(4))
                 for candidate in candidates for converse in (0, 1)}
    assert functions == set(range(16)) and sum(candidate.operation is not None for candidate in candidates) == 5
    mask_values = range(1 << PROFILE_COUNT)
    comparisons = 0
    for truth, base in product(candidates, (8, 60, 136, 188)):
        changed = base ^ 5
        observed = {point: (((changed if truth.partitions[point] else base) >> profile) & 1)
                    for point, profile in profiles.items() if point < 8 or (point * 7 + base) % 11 < 4}
        predicted = version_space(candidates, profiles, observed)
        oracle = []
        for candidate in candidates:
            sides = 1 if candidate.field is None else 2
            tables = [[mask for mask in mask_values if all(((mask >> profiles[point]) & 1) == answer
                      for point, answer in observed.items() if candidate.partitions[point] == side)] for side in range(sides)]
            if all(tables):
                oracle.append((candidate, tuple(product(*tables))))
        assert sum(count for _, _, count in predicted) == sum(len(masks) for _, masks in oracle)
        for point, profile in profiles.items():
            total = ones = 0
            for candidate, assignments in oracle:
                ones += sum((masks[candidate.partitions[point]] >> profile) & 1 for masks in assignments)
                total += len(assignments)
            assert outcomes(predicted, profile, point) == (total - ones, ones)
            comparisons += 1

    target = next(candidate for candidate in candidates if candidate.operation == "xor")
    evidence = [(str(point), Evidence(point, (((188 if target.partitions[point] else 60) >> profile) & 1), "intervention"))
                for point, profile in profiles.items()]
    independent = lambda ids: {identity: f"call/{identity}" for identity in ids}
    grid = RequestConditionGrid(points, active, columns, evidence, requests, candidates=candidates)
    established, _ = grid.qualify(independent)
    assert established[0] == target and established[1] == (60, 188)
    assert grid.qualify(lambda ids: dict.fromkeys(ids, "one-source"))[0] is None
    confounded = [{**request, "payload": {**request["payload"], "aux": "a" if row[left] else "b"}}
                  for request, row in zip(requests, points, strict=True)]
    altered = RequestConditionGrid(points, active, columns, evidence, confounded, candidates=candidates)
    assert altered.complete_tables() is not None and altered.qualify(independent) == (None, None)

    # Three observed corners also fit a constant table. The fourth distinguishes the conjunction.
    partial = [(str(point), Evidence(point, (60 >> profile) & 1, "intervention"))
               for point, profile in profiles.items() if point // PROFILE_COUNT < 3]
    legacy = RequestConditionGrid(points, active, columns, partial, requests)
    legacy_view, _ = legacy.qualify(independent)
    assert legacy_view[0].field is None and legacy_view[1] == (60,)
    guarded = RequestConditionGrid(points, active, columns, partial, requests, candidates=candidates)
    probe = distinguishing_probe(guarded, independent)
    assert guarded.qualify(independent)[0] is None and probe // PROFILE_COUNT == 3
    assert outcomes(guarded.state, 7, 31)[0] and outcomes(guarded.state, 7, 31)[1]
    return {"run": 650, "representedBooleanFunctions": sorted(functions), "exactSupportChecks": comparisons,
            "singleSourceRejected": True, "rawConfoundingRejected": True,
            "legacyUnseenCorner": {"singleGrammarForecast": (60 >> 7) & 1, "conjunctionOutcome": (188 >> 7) & 1,
                                    "compoundGrammarAbstained": True, "nextProbe": probe}}


def distinguishing_probe(grid, read_sources):
    class Probe:
        @staticmethod
        def joint_check(_anchor, point):
            return point

    return grid.next_query(Probe(), read_sources)


def declaration(role):
    (scope, rows, payloads), schema = supplier.declaration(role, cube=True, replicas=LEVELS**2)
    keep = [index for index, row in enumerate(rows)
            if row["batch"] < LEVELS**2 - 1 and (row["bad"] or not row["batch"])]
    points = [scope["points"][index] for index in keep]
    rows = [rows[index] for index in keep]
    payloads = [payloads[index] for index in keep]
    for row, point in zip(rows, points, strict=True):
        first, second = divmod(row["batch"], LEVELS)
        group, field = PAYLOAD_PATHS[role]
        point["payload"][group][field] = first
        group, field = supplier.CONTEXT_PATHS[role]
        point["context"] = {group: {field: second}}
    scope.update(points=points, adaptive_joint_probes=True, require_complete_joint_grid=True,
                 three_role_joint_readout=True, discover_request_condition=True, compound_request_conditions=True,
                 prioritize_condition_contrasts=True)
    return (scope, rows, payloads), schema


def expected_condition(role):
    _, operator, payload_cut, context_cut, _ = TRIALS[role]
    # Candidate fields sort by location, so the execution context is the first term.
    return {"operator": operator, "terms": [
        {"location": "context", "path": list(supplier.CONTEXT_PATHS[role]), "operator": "<", "threshold": context_cut},
        {"path": list(PAYLOAD_PATHS[role]), "operator": ">=" if operator == "and" else "<", "threshold": payload_cut}]}


def quadrant(row, role):
    _, _, payload_cut, context_cut, _ = TRIALS[role]
    first, second = divmod(row["batch"], LEVELS)
    return first < payload_cut, second < context_cut


def qualified_trial(arm, role):
    active = {point for point, row in enumerate(arm.rows) if row["bad"]}
    for point in sorted(active):
        if not arm.rows[point]["batch"]:
            arm.observe(point)
    arm.acquire(verify_stale=True)
    initial = {point: arm.actuals[point] for point in sorted(arm.touched)}
    assert len(initial) == PROFILE_COUNT and all(row["status"] == "abstained" for row in supplier.read_all(arm, active).values())
    probes = intervene(arm)
    names = sorted(arm.measured, reverse=True)
    profiles = {point: sum(arm.measured[name][point] << bit for bit, name in enumerate(names)) for point in sorted(active)}
    points = [arm.schema.measure(payload, context=context) for payload, context in zip(arm.payloads, arm.contexts, strict=True)]

    def fixed_observe(point):
        assert arm.execute_point(point) == arm.receipts[point]["outcome"]
        return arm.receipts.pop(point)

    fixed, fixed_state = replay(condition_candidates(points, tuple(profiles), compound=True), profiles, initial,
                                fixed_observe, budget=len(probes))
    assert len(fixed) == len(probes)
    evidence = {point: arm.actuals[point] for point in arm.touched}
    legacy = version_space(condition_candidates(points, tuple(profiles)), profiles, evidence)
    held = sorted(active - arm.touched - {entry["point"] for entry in fixed})
    counts = [sum(quadrant(arm.rows[point], role) == quadrant_value for point in held)
              for quadrant_value in product((False, True), repeat=2)]
    assert len(held) >= 12 and min(counts) >= 2, (role, counts)
    forecasts = supplier.read_all(arm, held)
    predictions = {"fixed": {point: decide(outcomes(fixed_state, profiles[point], point)) for point in held},
                   "single": {point: decide(outcomes(legacy, profiles[point], point)) if legacy else None for point in held}}
    seal = sha256(supplier.canonical((forecasts, predictions)).encode()).hexdigest()
    assert all(reply.get("request_condition") == expected_condition(role) for reply in forecasts.values()), (role, forecasts)
    answers = {point: arm.execute_point(point) for point in held}
    assert seal == sha256(supplier.canonical((forecasts, predictions)).encode()).hexdigest()
    delta = max(abs(forecasts[point]["probability"] - outcome) for point, outcome in answers.items())
    assert delta <= .002
    return {"initial": initial, "probes": probes, "fixedProbes": fixed, "heldByQuadrant": counts,
            "forecasts": forecasts, "heldReceipts": {point: arm.receipts[point] for point in held},
            "predictions": predictions, "forecastSeal": seal, "maxDirectDelta": delta,
            "comparisons": {name: {"correct": sum(value == answers[point] for point, value in scored.items()),
                                   "abstained": sum(value is None for value in scored.values())}
                            for name, scored in predictions.items()}}


def repair(role, arm, trial, peer, peer_trial):
    _, operator, _, _, flip = TRIALS[role]
    label = supplier.CUBE_ALIASES[role][flip]
    previous = trial["forecasts"]
    targets = []
    for observation in trial["probes"]:
        record = observation["event"]
        row = arm.rows[record["point"]]
        first, second = quadrant(row, role)
        depends = not first and second if operator == "and" else first ^ second
        if row["profile"] == label and depends:
            targets.append(record["event_id"])
    assert targets
    for target in targets:
        arm.record(f"withdraw-{target[:16]}", "retract", target=target)
    withdrawn = supplier.read_all(arm, previous)
    assert all(row["status"] == "abstained" for row in withdrawn.values())
    assert supplier.read_all(peer, peer_trial["forecasts"]) == peer_trial["forecasts"]
    recovered = intervene(arm)
    seen = {probe["event"]["point"] for probe in recovered}
    expected = {point: {**reply, "revision": arm.revision, "status": "certified" if point in seen else reply["status"]}
                for point, reply in previous.items()}
    assert supplier.read_all(arm, previous) == expected
    return {"withdrawn": targets, "recovery": recovered, "forecasts": expected}


def run(checkpoint, weights, release, *, windows=0, workdir=None):
    with TemporaryDirectory(prefix="rtm-compound-request-", dir=workdir) as folder, ExitStack() as resources:
        root = Path(folder)
        cases, adapters, signatures = {}, {}, {}
        for role, (mask, *policy) in TRIALS.items():
            path = root / f"{role}.sqlite"
            supplier.initialize_provider(path, mask=mask)
            if role == "http":
                tool = resources.enter_context(persistent_http_tool(
                    publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                    provider=partial(supplier.provider, path, role, cube=True, compound_condition=policy)))
            else:
                tool = resources.enter_context(grouped.mcp_tool(supplier.__file__, structured=True, arguments=(
                    str(path), "--cube", "--compound-condition", *map(str, policy))))
            cases[role], schema = declaration(role)
            adapters[role], signatures[role] = supplier.provider_adapter(role, schema, tool, cube=True)
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(part for scope in supplier.SCOPES.values() for part in ("--versioned-execution-scope", scope)))
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (process, read, write):
            arms = {role: ContextTrial(read, write, adapters[role], case) for role, case in cases.items()}
            trials = {role: qualified_trial(arm, role) for role, arm in arms.items()}
            recovered = repair("http", arms["http"], trials["http"], arms["mcp"], trials["mcp"])
            stable = {"http": recovered["forecasts"], "mcp": trials["mcp"]["forecasts"]}
            if windows:
                started = datetime.now(timezone.utc).isoformat()
                workload = mixed_load(arms, stable, executor, windows)
                ended = datetime.now(timezone.utc).isoformat()
                for role, arm in arms.items():
                    stable[role] = {point: {**reply, "revision": arm.revision} for point, reply in stable[role].items()}
                    assert supplier.read_all(arm, stable[role]) == stable[role]
                interrupted, killed = interrupt_append(process, database, arms["mcp"])
            else:
                supplier.stop(process)
        if windows:
            peer = arms["mcp"]
            last_committed, _ = Ledger(database).get(peer.name)
            assert last_committed in (peer.revision, peer.revision + 1)
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (_, read, write):
            for arm in arms.values():
                arm.reads, arm.writes = read, write
            if windows:
                revision = peer.revision + 1
                status, reply = peer.request("POST", "events", interrupted)
                assert status == (200 if last_committed == revision else 201) and reply["revision"] == revision
                assert peer.request("POST", "events", interrupted) == (200, {"revision": revision, "replayed": True})
                peer.revision = revision
                stable["mcp"] = {point: {**answer, "revision": revision} for point, answer in stable["mcp"].items()}
            for role, expected in stable.items():
                assert supplier.read_all(arms[role], expected) == expected
            if windows:
                recovery_seconds = monotonic() - killed
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", database, *common], timeout=600 if windows else 280))
        assert audit == {arm.name: arm.revision for arm in arms.values()}
        if windows:
            with closing(sqlite3.connect(database)) as db:
                journal = db.execute("PRAGMA journal_mode").fetchone()[0]
                matches, = db.execute("SELECT count(*) FROM events WHERE name=? AND event_id=?",
                                      (peer.name, interrupted["event_id"])).fetchone()
            assert matches == 1
            return {"run": 652, "release": release, "windows": windows, "windowSeconds": WINDOW,
                    "loadStartedUtc": started, "loadEndedUtc": ended, "load": workload,
                    "accepted": all(row["accepted"] for rows in workload.values() for row in rows) and recovery_seconds <= 90,
                    "recoverySeconds": recovery_seconds, "sqliteVersion": sqlite3.sqlite_version, "serviceJournal": journal,
                    "appendCount": matches, "restoredAfterRestart": True, "audit": audit,
                    "isolationForecasts": len(trials["mcp"]["forecasts"]),
                    "qualifiedForecasts": {role: len(result["forecasts"]) for role, result in trials.items()},
                    "signatures": {role: len(verified) for role, verified in signatures.items()}}
        return {"run": 651, "release": release, "trials": trials, "repair": recovered, "audit": audit,
                "signatures": {role: len(verified) for role, verified in signatures.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--windows", type=int, default=0)
    parser.add_argument("--workdir", type=Path)
    args = parser.parse_args()
    if args.exact:
        result = exact_checks()
    else:
        if not all((args.checkpoint, args.weights, args.release)):
            parser.error("Physical qualification requires checkpoint, weights and release")
        if args.windows < 0:
            parser.error("Expected zero or a positive number of load windows")
        result = run(args.checkpoint, args.weights, args.release, windows=args.windows, workdir=args.workdir)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
