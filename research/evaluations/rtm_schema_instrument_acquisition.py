"""Replay controlled hidden-policy cases through the native RTM CLI."""

import argparse
from contextlib import closing, contextmanager
from itertools import product
import json
from pathlib import Path
from random import Random
import secrets
import signal
import sqlite3
from statistics import mean
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

from werkzeug.serving import make_server
from werkzeug.wrappers import Request, Response

from rtm_model.tool_schema import ToolSchema
from rtm_schema_container_soak import DATABASE, VOLUME, container, docker, staged_model, volume_for
from rtm_schema_release import API, append, event, serve
from rtm_schema_transports import QuietHandler
from test_rtm_service import Client


ARGUMENTS = {"type": "object", "required": ["units", "profile"], "additionalProperties": False,
             "properties": {"units": {"type": "integer"}, "profile": {"type": "string"}}}
DOCUMENT = {"openapi": "3.1.2", "info": {"title": "Batch validation", "version": "1"},
            "paths": {"/validate": {"post": {
                "requestBody": {"required": True, "content": {"application/json": {"schema": ARGUMENTS}}},
                "responses": {"200": {"description": "Accepted"}, "422": {"description": "Rejected"}},
            }}}}
SCHEMA = ToolSchema.from_openapi(DOCUMENT, "/validate", "post")
PROFILES = ("fir", "oak", "elm")
DESCRIPTIONS = ("Reads the display theme code used to paint the confirmation page.",
                "Reads the order used when listing completed jobs in the history view.",
                "Reads a short identifier used to label unrelated diagnostic console messages.")
PATTERNS = ((1, 3, 5), (5, 1, 3), (3, 5, 1), (5, 3, 1),
            (3, 1, 5), (1, 5, 3), (5, 1, 3), (3, 5, 1))


def fixture(number):
    rng = Random(f"rtm/240/{number}")
    positions = [f"ch-{rng.randrange(1 << 36):09x}" for _ in range(4)]
    positions.sort()
    relevant = positions[number % 4]
    native = number < 4
    label = "SQLite import" if native else "HTTP upload validator"
    descriptions = iter(DESCRIPTIONS)
    channels = {name: (f"Reads the current maximum accepted number of items for this profile in the {label}."
                       if name == relevant else next(descriptions)) for name in positions}
    rows = [{"units": units, "profile": profile} for units, profile in product(range(7), PROFILES)]
    rng.shuffle(rows)
    scope = f"case-{number}"
    declaration = {"name": scope, "schema": SCHEMA.document, "compound": False,
                   "points": [{"payload": row, "context": {}} for row in rows],
                   "instrumentation": {"purpose": f"Predict whether the {label} rejects a request with too many items.",
                                       "channels": channels}}
    return scope, {"declaration": declaration, "native": native, "rows": rows, "labels": positions,
                   "relevant": relevant, "limits": dict(zip(PROFILES, PATTERNS[number], strict=True))}


@contextmanager
def transport(cases):
    @Request.application
    def tool(request):
        case = cases[request.args["scope"]]
        if request.method == "GET" and request.path == "/setting":
            values = read_setting(case, request.args["instrument"])
            return Response(json.dumps(values), content_type="application/json")
        payload = request.get_json()
        if request.path != "/validate" or not SCHEMA.validator.is_valid(payload):
            return Response("{}", status=400, content_type="application/json")
        rejected = payload["units"] > case["limits"][payload["profile"]]
        return Response("{}", status=422 if rejected else 200, content_type="application/json")

    with make_server("127.0.0.1", 0, tool, request_handler=QuietHandler, threaded=True) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield Client(server.server_port, "")
        finally:
            server.shutdown()
            thread.join()


def read_setting(case, channel):
    if channel == case["relevant"]:
        return case["limits"]
    return dict(zip(PROFILES, (17, 11, 19), strict=True))


def acquire(tool, case, scope, channel):
    if case["native"]:
        with closing(sqlite3.connect(case["database"])) as db:
            table = "setting" if channel == case["relevant"] else "display"
            readings = dict(db.execute(f"SELECT profile, value FROM {table}"))
    else:
        status, readings = tool.request("GET", f"/setting?scope={scope}&instrument={channel}", auth=False)
        assert status == 200
    return [readings[row["profile"]] for row in case["rows"]]


def execute(tool, case, scope, i):
    row = case["rows"][i]
    if not case["native"]:
        status, _ = tool.request("POST", f"/validate?scope={scope}", row, auth=False)
        assert status in (200, 422)
        return int(status == 422)
    with closing(sqlite3.connect(case["database"])) as db:
        try:
            db.execute("INSERT INTO target SELECT ?, value FROM setting WHERE profile=?", (row["units"], row["profile"]))
        except sqlite3.IntegrityError:
            return 1
    return 0


def forecast(client, scope, row, values=None):
    query = {"payload": row, "context": {}, "schema_sha256": SCHEMA.digest}
    if values is not None:
        query["measurements"] = values
    code, result = client.request("POST", f"{API}/{scope}/forecast", query)
    assert code == 200
    return result


def measurement(client, scope, revision):
    status, plan = client.request("GET", f"{API}/{scope}/instrument-plan")
    assert status == 200 and plan["revision"] == revision
    return plan["plan"]


def seed(read, write, tool, scope, case):
    indices = [i for i, row in enumerate(case["rows"]) if row["units"] == 3 and case["limits"][row["profile"]] != 3]
    assert len(indices) == 2
    for revision, i in enumerate(indices):
        receipt = event(SCHEMA, f"first-{revision}", revision, "observe", point=i, rejected=execute(tool, case, scope, i))
        append(write, scope, receipt)
    assert all(forecast(read, scope, row)["status"] == "abstained" for row in case["rows"])
    return set(indices)


def estimate(read, write, tool, scope, case, seen):
    plan = measurement(write, scope, 2)
    name = plan["instrument"]
    values = acquire(tool, case, scope, name)
    assert plan["point_count"] == len(values)
    receipt = event(SCHEMA, "measured", 2, "measure", instrument=name, values=values, plan_sha256=plan["plan_sha256"])
    assert append(write, scope, receipt) == {"revision": 3, "replayed": False}
    assert append(write, scope, receipt, expected=200) == {"revision": 3, "replayed": True}
    revision, latest, interventions = 3, None, 0
    for i in range(4):
        status, data = write.request("GET", f"{API}/{scope}/probe")
        assert status == 200 and data["revision"] == revision
        if data["plan"] is None:
            break
        check = data["plan"]
        point = check["point"]
        assert values[point] == values[check["anchor"]] and point not in seen
        result = execute(tool, case, scope, point)
        latest = event(SCHEMA, f"check-{i}", revision, "probe", point=point, rejected=result, plan_sha256=check["plan_sha256"])
        revision = append(write, scope, latest)["revision"]
        interventions += 1
        seen.add(point)

    def predict():
        return [forecast(read, scope, row, {name: values[i]}) for i, row in enumerate(case["rows"])]

    initial = predict()
    assert all(forecast(read, scope, row, {name: values[i] + 100})["status"] == "abstained"
               and forecast(read, scope, row)["status"] == "abstained" for i, row in enumerate(case["rows"]))
    if latest is not None:
        correction = event(SCHEMA, "correction", revision, "correct", target=latest["event_id"], rejected=1 - latest["rejected"])
        revision = append(write, scope, correction)["revision"]
        assert [p.get("probability") for p in predict()] != [p.get("probability") for p in initial]
        revision = append(write, scope, {**correction, "event_id": "restore", "expected_revision": revision,
                                        "rejected": latest["rejected"]})["revision"]
        assert predict() == [{**p, "revision": revision} for p in initial]
    predictions = predict()
    withheld = sorted(set(range(len(case["rows"]))) - seen)
    scores = [(predictions[i].get("probability", 0.5) - execute(tool, case, scope, i)) ** 2 for i in withheld]
    return (receipt, name, values, predictions, revision), {
        "scope": scope, "actualTool": "sqlite" if case["native"] else "openapi-http",
        "selectedRelevant": name == case["relevant"], "fixedFirstRelevant": case["labels"][0] == case["relevant"],
        "interventions": interventions, "withheld": len(withheld), "brier": mean(scores),
        "covered": sum("probability" in predictions[i] for i in withheld)}


def evaluate(service, audit, cases, tool):
    guard = "guard"
    checked, trials = {}, []
    with service() as (read, write, kill):
        observed = {scope: seed(read, write, tool, scope, case) for scope, case in cases.items()}
        assert read.request("GET", f"{API}/{guard}/instrument-plan")[0] == 401
        stale = measurement(write, guard, 2)
        stale_receipt = event(SCHEMA, "uncommitted", 2, "measure", instrument=stale["instrument"],
                              values=acquire(tool, cases[guard], guard, stale["instrument"]), plan_sha256=stale["plan_sha256"])
        status, denied = write.request("POST", f"{API}/case-0/events", stale_receipt)
        assert status == 409 and denied["error"] == "stale_measurement"
        for scope, case in cases.items():
            if scope != guard:
                checked[scope], trial = estimate(read, write, tool, scope, case, observed[scope])
                trials.append(trial)
        kill()
    with service() as (read, write, _kill):
        status, denied = write.request("POST", f"{API}/{guard}/events", stale_receipt)
        assert status == 409 and denied["error"] == "stale_measurement"
        started = monotonic()
        previous_plan = measurement(write, guard, 2)
        measurement_replay = monotonic() - started
        assert previous_plan["instrument"] == stale["instrument"]
        extra = event(SCHEMA, "new-evidence", 2, "observe", point=0, rejected=execute(tool, cases[guard], guard, 0))
        assert append(write, guard, extra)["revision"] == 3
        status, denied = write.request("POST", f"{API}/{guard}/events", {**stale_receipt, "expected_revision": 3,
                                                                         "plan_sha256": previous_plan["plan_sha256"]})
        assert status == 409 and denied["error"] == "stale_measurement"
        for scope, (receipt, name, values, predictions, _revision) in checked.items():
            assert [forecast(read, scope, row, {name: values[i]}) for i, row in enumerate(cases[scope]["rows"])] == predictions
            assert append(write, scope, receipt, expected=200) == {"revision": 3, "replayed": True}
    assert audit() == {guard: 3, **{scope: record[-1] for scope, record in checked.items()}}
    return trials, measurement_replay


def native_trials(common, directory, cases, tool, viewer, executor):
    db = directory / "scope.sqlite3"

    @contextmanager
    def service():
        with serve(directory, common, db, viewer, executor) as (process, read, write):
            def kill():
                process.kill()
                assert process.wait(timeout=15) == -signal.SIGKILL

            yield read, write, kill

    def audit():
        command = [sys.executable, "-m", "rtm_service", "audit-schema", *common, "--db", str(db)]
        return json.loads(run(command, check=True, capture_output=True, text=True, timeout=45).stdout)

    return evaluate(service, audit, cases, tool)


def linux_trials(image, checkpoint, manifest, cases, tool, viewer, executor):
    ready = []
    with staged_model(image, checkpoint) as (model, size, staging), volume_for(image, manifest, viewer, executor) as ledger:
        @contextmanager
        def service():
            with container(image, ledger, checkpoint, viewer, executor, checkpoint_volume=model,
                           ready_limit=90 if ready else 120) as (name, read, write, startup):
                ready.append(startup)
                read.timeout = write.timeout = 45

                def kill():
                    docker("kill", "--signal", "KILL", name)
                    assert docker("inspect", name, "--format", "{{.State.ExitCode}}") == "137"

                yield read, write, kill

        def audit():
            return json.loads(docker("run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp",
                                     "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                                     "--env", "HF_HOME=/tmp/hf", "-v", f"{ledger}:{VOLUME}",
                                     "--mount", f"type=volume,src={model},dst=/opt/model,readonly", image,
                                     "audit-schema", "--db", DATABASE, "--checkpoint", "/opt/model",
                                     "--schema-manifest", VOLUME + "/manifest",
                                     "--memory-weights", "/app/research/models/rtm-persistent-sparse.safetensors"))

        trials, measurement_replay = evaluate(service, audit, cases, tool)
    metadata = json.loads(docker("image", "inspect", image))[0]
    assert (metadata["Os"], metadata["Architecture"]) == ("linux", "arm64")
    return trials, {"image": metadata["Id"], "startupSeconds": ready[0], "recoverySeconds": ready[1],
                    "checkpointBytes": size, "stagingSeconds": staging, "reissuedMeasurementSeconds": measurement_replay}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--image", help="Run the same trial against this Linux ARM64 image.")
    parser.add_argument("--require-ranking-reuse", action="store_true", help="Require a reissued plan within five seconds.")
    args = parser.parse_args()
    if bool(args.weights) == bool(args.image):
        parser.error("Specify --weights for the native CLI or --image for the Linux container.")
    if args.require_ranking_reuse and not args.image:
        parser.error("Ranking reuse is scored in the Linux deployment trial.")
    signal.alarm(900 if args.image else 360)
    started = monotonic()
    cases = dict(fixture(number) for number in range(8))
    guard = fixture(7)[1]
    cases["guard"] = guard
    guard["declaration"] = {**guard["declaration"], "name": "guard"}
    with TemporaryDirectory(prefix="rtm-instruments-") as tmp, transport(cases) as tool:
        directory = Path(tmp)
        for scope, case in cases.items():
            if case["native"]:
                case["database"] = directory / f"{scope}.sqlite3"
                with closing(sqlite3.connect(case["database"])) as db, db:
                    db.execute("CREATE TABLE setting(profile TEXT PRIMARY KEY, value INTEGER)")
                    db.execute("CREATE TABLE display(profile TEXT PRIMARY KEY, value INTEGER)")
                    db.execute("CREATE TABLE target(units INTEGER, quota INTEGER, CHECK(units <= quota))")
                    db.executemany("INSERT INTO setting VALUES (?, ?)", case["limits"].items())
                    db.executemany("INSERT INTO display VALUES (?, ?)", zip(PROFILES, (17, 11, 19), strict=True))
        manifest = directory / "scopes.json"
        declarations = {"scopes": [case["declaration"] for case in cases.values()]}
        manifest.write_text(json.dumps(declarations))
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        for role, token in (("viewer", viewer), ("executor", executor)):
            path = directory / role
            path.touch(mode=0o600)
            path.write_text(token)
        report = {}
        if args.image:
            trials, report = linux_trials(args.image, args.checkpoint, declarations, cases, tool, viewer, executor)
        else:
            common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights), "--schema-manifest", str(manifest))
            trials, _ = native_trials(common, directory, cases, tool, viewer, executor)
    heldout = sum(row["withheld"] for row in trials)
    brier = sum(row["brier"] * row["withheld"] for row in trials) / heldout
    relevant = sum(row["selectedRelevant"] for row in trials)
    probed = sum(row["interventions"] > 0 for row in trials)
    passed = relevant >= 7 and probed >= 7 and brier <= 0.08 and 0.25 - brier >= 0.12
    if args.require_ranking_reuse:
        passed = passed and report["reissuedMeasurementSeconds"] <= 5
    run_id = 243 if args.require_ranking_reuse else 241 if args.image else 240
    print(json.dumps({"run": run_id, "seconds": monotonic() - started,
                      "decision": "keep" if passed else "discard", **report,
                      "relevantSelections": relevant, "fixedFirstSelections": sum(row["fixedFirstRelevant"] for row in trials),
                      "scopesWithRealInterventions": probed, "withheldCalls": heldout,
                      "brier": {"original": 0.25, "withMeasurement": brier}, "exactCorrectionAndRestart": True,
                      "rejectedStaleAndForeignPlans": True, "trials": trials}, indent=2))


if __name__ == "__main__":
    main()
