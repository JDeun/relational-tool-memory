"""Exercise a semantic provider policy change before the forecast begins."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from rtm_service.shadow import export
from rtm_service.versioned_execution import execute_versioned
from rtm_schema_optional_arguments import mcp, openapi, request_payload
from rtm_schema_release import API, append, event, serve
from rtm_schema_versioned_execution import VersionedCaptureTrial


GRID = (0, 2, 3, 4, 6, 8, 9, 10, 12)
HELD = (1, 5, 7, 11)
REFERENCE = sha256(b"rtm/policy-change/neutral-comparator/1").hexdigest()


class Arm:
    def __init__(self, name, tool, *, bound=False, expanded=False):
        self.name, self.tool = name, tool
        self.schema = tool[0]
        self.route = f"{API}/{name}"
        self.revision = 0
        self.bound = bound
        self.grid = (*GRID, 14, 16) if expanded else GRID
        self.held = (*HELD, 13, 15) if expanded else HELD

    def payload(self, amount):
        return request_payload(self.name, amount, 2, numeric=True)

    def manifest(self):
        return {"name": self.name, "schema": self.schema.document, "compound": False, "bounded_forecast": True,
                "presence_paths": [self.tool[2]], "optional_integer_paths": [self.tool[2]],
                **({"bind_policy_version": True} if self.bound else {}),
                "points": [{"payload": self.payload(amount), "context": {}} for amount in self.grid]}

    def execute(self, writer, amount, identity, *, capture=None):
        hooks = self.tool[6]
        attempt = sha256(f"{self.name}/{identity}".encode()).hexdigest()
        query = {"payload": self.payload(amount), "context": {}, "schema_sha256": self.schema.digest}

        def snapshot(_):
            return {**hooks["snapshot"](), "measurements": {}}

        def forecast(body):
            if capture is not None:
                return capture.forecast(captured, body, reference_ppm=500_000)
            status, response = writer.request("POST", f"{self.route}/versioned-forecast", body)
            assert status == 200, (status, response)
            return response

        def dispatch(body, version, key):
            if capture is not None:
                capture.dispatch(captured, version, key)
            return hooks["execute"](body["payload"], version, key)

        captured = SimpleNamespace(name=self.name, writes=writer, reads=self.reader) if capture is not None else None
        result = execute_versioned(query, attempt, snapshot=snapshot, forecast=forecast, execute=dispatch)
        assert result["status"] == "completed", result
        if capture is not None:
            capture.outcome(captured, result)
        return result

    def record(self, writer, result, point, kind, **details):
        if self.bound:
            details["policy_version"] = result["policy_version"]
        entry = event(self.schema, f"evidence-{self.revision}", self.revision, kind,
                      point=point, rejected=result["outcome"], **details)
        self.revision = append(writer, self.name, entry)["revision"]
        return entry

    def learn(self, writer, epoch):
        observations = []
        for point in (0, len(self.grid)-1):
            observed = self.execute(writer, self.grid[point], f"seed/{epoch}/{point}")
            observations.append(self.record(writer, observed, point, "observe"))
        probes = []
        for index in range(len(self.grid)):
            status, response = writer.request("GET", f"{self.route}/probe")
            assert status == 200 and response["revision"] == self.revision, response
            plan = response["plan"]
            if plan is None:
                break
            point = plan["point"]
            observed = self.execute(writer, self.grid[point], f"probe/{epoch}/{index}")
            probes.append(self.record(writer, observed, point, "probe", plan_sha256=plan["plan_sha256"]))
        assert probes
        return observations, probes

    def outcomes(self, writer, label, *, capture=None):
        return [self.execute(writer, amount, f"held/{label}/{amount}", capture=capture) for amount in self.held]

    def activate(self, writer, version):
        message = event(self.schema, f"policy-{self.revision}", self.revision, "policy_epoch", policy_version=version)
        self.revision = append(writer, self.name, message)["revision"]
        assert writer.request("POST", f"{self.route}/events", message) == (200, {"replayed": True, "revision": self.revision})

    def query(self, amount):
        return {"payload": self.payload(amount), "context": {}, "schema_sha256": self.schema.digest}

    def snapshot_forecasts(self, writer, label, version):
        forecasts = []
        for amount in self.held:
            body = {"attempt": sha256(f"{self.name}/snapshot/{label}/{amount}".encode()).hexdigest(),
                    "policy_version": version, "forecast": self.query(amount)}
            status, response = writer.request("POST", f"{self.route}/versioned-forecast", body)
            assert status == 200 and response["revision"] == self.revision, (status, response)
            forecasts.append(response.get("probability"))
        return forecasts

    def reject(self, writer, body, code):
        status, response = writer.request("POST", f"{self.route}/events", body)
        assert status == 409 and response["error"] == code, (status, response)

    def evaluate_binding(self, reader, writer, capture):
        self.reader = reader
        prior = None
        results = []
        for epoch, capacity in enumerate((3, 8, 3)):
            assert self.tool[3](capacity, False) == {"configured": True}
            version = self.tool[6]["snapshot"]()["policy_version"]
            before = None
            if prior is not None:
                past_version, old_observation, old_probe = prior
                assert version != past_version
                before = score(self.outcomes(writer, f"guarded-{epoch}", capture=capture))
                assert before["predicted"] == 0, before
            self.activate(writer, version)
            assert self.snapshot_forecasts(writer, f"empty-{epoch}", version) == [None]*len(self.held)
            if prior is not None:
                stale = {**old_observation, "expected_revision": self.revision, "event_id": f"stale-{epoch}"}
                self.reject(writer, stale, "evidence_policy_version_conflict")
                self.reject(writer, event(self.schema, f"reuse-{epoch}", self.revision, "policy_epoch",
                                          policy_version=past_version), "policy_version_reused")
                probe = {**old_probe, "expected_revision": self.revision, "policy_version": version,
                         "event_id": f"old-plan-{epoch}"}
                self.reject(writer, probe, "stale_probe")
                assert writer.request("POST", f"{self.route}/events", old_observation) == (
                    200, {"replayed": True, "revision": old_observation["expected_revision"]+1})
            observations, probes = self.learn(writer, epoch)
            final = self.outcomes(writer, f"learned-{epoch}", capture=capture)
            observed = score(final)
            missing = [amount for amount, row in zip(self.held, final, strict=True) if row["forecast"]["status"] == "abstained"]
            assert observed["wrong"] == 0, (self.name, capacity, observed)
            if prior is not None:
                assert self.snapshot_forecasts(writer, f"retired-{epoch}", past_version) == [None]*len(self.held)
            plain = reader.request("POST", f"{self.route}/forecast", self.query(self.held[0]))
            assert plain == (200, {"status": "abstained", "revision": self.revision}), plain
            results.append({"capacity": capacity, "beforeActivation": before, "afterLearning": observed,
                            "abstainedInputs": missing, "realInterventions": len(probes)})
            prior = (version, observations[0], probes[0])
        intervention = prior[2]
        confirmed = self.execute(writer, self.grid[intervention["point"]], "independent-recheck")
        observed = intervention["rejected"]
        assert confirmed["outcome"] == observed
        self.record(writer, confirmed, intervention["point"], "observe")
        expected = self.snapshot_forecasts(writer, "before-amend", version)
        for label, rejected in (("contradiction", 1-observed), ("restored", observed)):
            command = event(self.schema, label, self.revision, "correct", policy_version=version,
                            target=intervention["event_id"], rejected=rejected)
            self.revision = append(writer, self.name, command)["revision"]
            changed = self.snapshot_forecasts(writer, label, version)
            assert changed == ([None]*len(self.held) if label == "contradiction" else expected), (label, changed, expected)
        return {"epochs": results, "correctionRestored": True, "retiredEvidenceRejected": True}, (version, expected)


def score(rows):
    probabilities = [row["forecast"].get("probability") for row in rows]
    labels = [row["outcome"] for row in rows]
    return {"attempts": len(rows), "predicted": sum(p is not None for p in probabilities),
            "wrong": sum(p is not None and int(p >= .5) != truth for p, truth in zip(probabilities, labels, strict=True)),
            "versions": sorted({row["policy_version"] for row in rows})}


def run(checkpoint, weights, release=None, *, expanded=False):
    with TemporaryDirectory(prefix="rtm-policy-bound-learning-") as temp, openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = tuple(Arm(name, tool, bound=release is not None, expanded=expanded)
                     for name, tool in (("openapi", http), ("mcp", parcel)))
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms]}))
        reader, writer = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(reader)
        (root / "executor").write_text(writer)
        args = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        versioned = tuple(arg for arm in arms for arg in ("--versioned-execution-scope", arm.name))
        results = {}
        if release is not None:
            return evaluate_bound(root, reader, writer, args, versioned, arms, release, expanded=expanded)
        with serve(root, (*args, *versioned), root / "schema.sqlite", reader, writer, startup_timeout=180) as (_, _, client):
            for arm in arms:
                assert arm.tool[3](3, False) == {"configured": True}
                _, probes = arm.learn(client, "initial")
                before = score(arm.outcomes(client, "before"))
                assert before["predicted"] == len(HELD) and before["wrong"] == 0, before
                assert arm.tool[3](8, False) == {"configured": True}
                after = score(arm.outcomes(client, "after"))
                assert before["versions"] != after["versions"] and after["wrong"] >= 2, (before, after)
                results[arm.name] = {"initial": before, "afterPolicyChange": after, "initialProbes": len(probes)}
        return {"run": 398, "reproduced": True, "results": results, "approvedCustomerCases": 0}


def evaluate_bound(root, reader, writer, args, versioned, arms, release, *, expanded):
    database = root / "schema.sqlite"
    capture = VersionedCaptureTrial(root, release, tuple(arm.name for arm in arms), external_reference=REFERENCE)
    options = (*args, *versioned, "--shadow-config", capture.config)
    results, replay = {}, {}
    with serve(root, options, database, reader, writer, startup_timeout=180) as (process, view, client):
        for arm in arms:
            results[arm.name], replay[arm.name] = arm.evaluate_binding(view, client, capture)
        process.kill()
        assert process.wait(timeout=20) < 0
    with serve(root, options, database, reader, writer, startup_timeout=180) as (_, _, client):
        for arm in arms:
            version, expected = replay[arm.name]
            assert arm.snapshot_forecasts(client, "after-restart", version) == expected
    command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *args)
    audit = json.loads(subprocess.check_output(command, timeout=180))
    assert audit == {arm.name: arm.revision for arm in arms}
    path = root / "traces.jsonl"
    recorded = export(root / "shadow.sqlite3", path)
    with path.open() as stream:
        header = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    held_count = sum(len(arm.held) for arm in arms)
    expected_count = held_count * 5
    assert recorded["cases"] == recorded["labeled"] == capture.trials == len(rows) == expected_count, recorded
    gaps = [(name, epoch, amount) for name, result in results.items() for epoch, state in enumerate(result["epochs"])
            for amount in state["abstainedInputs"]]
    abstentions = sum(row["status"] == "abstained" for row in rows)
    assert abstentions == 2 * held_count + len(gaps)
    assert all(row["reference_probability"] == .5 for row in rows)
    accepted = gaps == ([("mcp", 1, 7)] if expanded else [])
    return {"run": 400 if expanded else 399, "accepted": accepted, "results": results, "restartReplayed": held_count,
            "ledgerAudit": audit, "capture": {"comparison": header["comparison"], "registered": len(rows),
              "labeled": recorded["labeled"], "abstained": abstentions},
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bound-release")
    parser.add_argument("--coverage-followup", action="store_true")
    args = parser.parse_args()
    if args.coverage_followup and args.bound_release is None:
        parser.error("--coverage-followup requires --bound-release")
    print(json.dumps(run(args.checkpoint, args.weights, args.bound_release, expanded=args.coverage_followup), indent=2))
