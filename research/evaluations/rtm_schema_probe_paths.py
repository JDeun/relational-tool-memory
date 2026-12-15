"""Compare active planning on sparse approved input grids through two real tools."""

import argparse
from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

from rtm_model.discovery import Discovery, Evidence
from rtm_model.qwen import PersistentRTM
from rtm_schema_release import API, append, event, serve
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload
from rtm_unlogged_conditions import brier


GRIDS = (
    (((1, 5), (2, 1), (2, 3), (3, 1), (4, 1), (4, 6), (5, 4), (6, 2)), (1, 2, 6)),
    (((1, 3), (1, 4), (1, 5), (3, 5), (3, 6), (4, 4), (6, 1), (6, 5)), (0, 3, 7)),
)
BUDGET = 2


def fixed_order(points, actions, initial, execute):
    model = Discovery(points, bounded_forecast=True)
    seen = set(initial)
    for point, outcome in initial.items():
        model.observe(f"initial-{point}", Evidence(point, outcome))
    for _ in range(BUDGET):
        possible = [point for point, action in enumerate(actions) if point not in seen
                    and any(sum(a != b for a, b in zip(action, actions[anchor], strict=True)) == 1 for anchor in seen)]
        if not possible:
            break
        point = min(possible)
        model.observe(f"ordered-{point}", Evidence(point, execute(point), "intervention"))
        seen.add(point)
    return model, len(seen) - len(initial)


def probabilities(client, name, schema, queries):
    forecasts = []
    for payload in queries:
        status, result = client.request("POST", f"{API}/{name}/forecast",
                                        {"schema_sha256": schema.digest, "payload": payload, "context": {}})
        assert status == 200, (status, result)
        forecasts.append(result.get("probability"))
    return forecasts


def study(name, schema, execute, payloads, actions, seeds, read, write, candidate, decoder):
    queries = [payloads(*pair) for pair in product(range(1, 7), repeat=2) if pair not in actions]
    arguments = [payloads(*pair) for pair in actions]
    points = [schema.measure(payload, context={}) for payload in arguments]
    held = [schema.measure(payload, context={}) for payload in queries]
    initial = {point: execute(arguments[point]) for point in seeds}
    assert set(initial.values()) == {0, 1}
    revision = 0
    for point, outcome in initial.items():
        observed = event(schema, f"seed-{point}", revision, "observe", point=point, rejected=outcome)
        revision = append(write, name, observed)["revision"]
    before = probabilities(read, name, schema, queries)
    assert before == [None] * len(queries)
    fixed, calls = fixed_order(points, actions, initial, lambda point: execute(arguments[point]))
    fixed_predictions = [None if (decision := fixed.forecast_new(point)) is None else decoder[decision] for point in held]
    route = f"{API}/{name}/probe"
    track = []
    for step in range(BUDGET):
        status, body = write.request("GET", route)
        assert status == 200 and body["revision"] == revision, (status, body)
        plan = body["plan"]
        if plan is None:
            break
        point = plan["point"]
        seen = {*seeds, *(row["point"] for row in track)}
        assert point not in seen and plan["anchor"] in seen
        assert sum(a != b for a, b in zip(actions[point], actions[plan["anchor"]], strict=True)) == 1
        actual = execute(arguments[point])
        entry = event(schema, f"checked-{step}", revision, "probe", point=point,
                      rejected=actual, plan_sha256=plan["plan_sha256"])
        revision = append(write, name, entry)["revision"]
        assert write.request("POST", f"{API}/{name}/events", entry) == (200, {"replayed": True, "revision": revision})
        track.append(entry)
        if step == 0:
            assert plan["discriminating"] is False
            assert probabilities(read, name, schema, queries) == before
        else:
            assert "discriminating" not in plan
    assert len(track) == (BUDGET if candidate else 0), track
    forecast = probabilities(read, name, schema, queries)
    labels = [execute(payload) for payload in queries]

    if candidate:
        anchor = track[-1]
        repeated = execute(arguments[anchor["point"]])
        assert repeated == anchor["rejected"]
        revision = append(write, name, event(schema, "independent-recheck", revision, "observe",
                                           point=anchor["point"], rejected=repeated))["revision"]
        assert probabilities(read, name, schema, queries) == forecast
        opposite = event(schema, "wrong-edit", revision, "correct", target=anchor["event_id"], rejected=1-anchor["rejected"])
        revision = append(write, name, opposite)["revision"]
        corrected = probabilities(read, name, schema, queries)
        assert corrected == [None] * len(queries) and corrected != forecast
        revision = append(write, name, event(schema, "verified-edit", revision, "correct",
                                           target=anchor["event_id"], rejected=repeated))["revision"]
        assert probabilities(read, name, schema, queries) == forecast

    scores = brier(forecast, labels)
    wrong = sum(value is not None and int(value >= .5) != label for value, label in zip(forecast, labels, strict=True))
    return ({"holdout": {**scores, "misclassified": wrong}, "fixedOrder": {**brier(fixed_predictions, labels), "probes": calls},
             "probes": [row["point"] for row in track], "correctionRestored": bool(track), "revision": revision},
            queries, forecast)


def run(checkpoint, weights, commit, candidate):
    with TemporaryDirectory(prefix="rtm-probe-paths-") as directory, ExitStack() as stack:
        root = Path(directory)
        scopes, results, replay = {}, {}, {}
        providers = {"openapi": (http_endpoint, http_payload), "mcp": (mcp_endpoint, mcp_payload)}
        for provider, (connect, prepare) in providers.items():
            schema, execute, _ = stack.enter_context(connect())
            for index, (actions, seeds) in enumerate(GRIDS):
                name = f"{provider}-{index}"
                scopes[name] = schema, execute, prepare, actions, seeds
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [{"name": name, "schema": schema.document, "compound": False,
                       "bounded_forecast": True, "points": [{"payload": prepare(*pair, False, "request"), "context": {}}
                                                           for pair in actions],
                       **({"allow_probe_paths": True} if candidate else {})}
                       for name, (schema, _, prepare, actions, _) in scopes.items()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        common = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        database = root / "ledger.sqlite3"
        decoder = PersistentRTM.load(checkpoint, weights, scope="probe-path-score", warmup=False).decode_schema_outcomes()
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (process, read, write):
            for name, (schema, execute, prepare, actions, seeds) in scopes.items():
                results[name], queries, expected = study(name, schema, execute,
                    lambda size, limit: prepare(size, limit, False, "request"), actions, seeds, read, write, candidate, decoder)
                replay[name] = schema, queries, expected
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, common, database, viewer, executor, startup_timeout=180) as (_, read, _):
            for name, (schema, queries, expected) in replay.items():
                assert probabilities(read, name, schema, queries) == expected
        audit = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema",
                                                    "--db", database, *common], timeout=180))
        assert audit == {name: row["revision"] for name, row in results.items()}, audit

    if not candidate:
        assert all(row["holdout"]["covered"] == 0 for row in results.values()), results
    accepted = candidate and all(row["holdout"]["misclassified"] == 0 and row["holdout"]["queries"] >= 12
                                 and .25-row["holdout"]["brier"] >= .025
                                 and row["holdout"]["brier"] <= row["fixedOrder"]["brier"]
                                 for row in results.values())
    return {"run": 450 if candidate else 449, "releaseCommit": commit, "accepted": accepted, "scopes": results,
            "audited": audit, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.release_commit, args.candidate), indent=2, sort_keys=True))
