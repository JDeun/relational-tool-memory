"""Switch real text-policy providers under the same policy-bound schema."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Lock

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import event, serve, append
from rtm_schema_text_limits import GRID, TEXT_PATH, ScopeTrial, open_tools, payload
from rtm_service.versioned_execution import execute_versioned


APPROVED = tuple(dict.fromkeys(text for text, _ in GRID))
REQUESTS = {"http": ("a\u0308"*3, "é"*3, "東京a", "東京ab"),
            "mcp": ("𐐷aaaaaa", "a"*7, "a"*8, "éa"*3+"a")}


class ProviderSwitch:
    def __init__(self, original, successor):
        assert original[0].digest == successor[0].digest
        self.schema = original[0]
        self.providers = original, successor
        self.epoch = 0
        self.completed = set()
        self.lock = Lock()
        for _, _, configure, _ in self.providers:
            assert configure(7) == {"configured": True}

    def version(self):
        return f"unicode-policy-{self.epoch}"

    def switch(self):
        with self.lock:
            assert self.epoch == 0
            self.epoch = 1

    def snapshot(self, _):
        with self.lock:
            return {"policy_version": self.version(), "measurements": {}}

    def execute(self, request, version, attempt):
        with self.lock:
            current = self.version()
            base = {"attempt": attempt, "policy_version": current}
            if current != version:
                return {**base, "status": "policy_changed"}
            assert attempt not in self.completed
            _, invoke, _, _ = self.providers[self.epoch]
            outcome = invoke(request["payload"]["submission"]["text"])
            self.completed.add(attempt)
            return {**base, "status": "completed", "outcome": outcome}


class EpochTrial:
    def __init__(self, name, provider):
        self.provider = provider
        self.schema = ToolSchema(provider.schema.document, text_length_paths=[TEXT_PATH])
        self.scope = ScopeTrial(name, self.schema, rich=True)

    def manifest(self):
        return {"name": self.scope.name, "schema": self.schema.document, "compound": False,
                "bounded_forecast": True, "bind_policy_version": True, "text_length_paths": [TEXT_PATH],
                "points": [{"payload": payload(text), "context": {}} for text in APPROVED]}

    def request(self, text):
        return {"payload": payload(text), "schema_sha256": self.schema.digest, "context": {}}

    def predict(self, writer, body):
        status, result = writer.request("POST", f"{self.scope.route}/versioned-forecast", body)
        assert status == 200 and result["revision"] == self.scope.revision, (status, result)
        return result

    def operate(self, writer, text, identity, *, switch=False):
        attempt = sha256(f"{self.scope.name}/{identity}".encode()).hexdigest()

        def forecast(envelope):
            answer = self.predict(writer, envelope)
            if switch:
                assert answer["status"] == "predicted"
                self.provider.switch()
            return answer

        return execute_versioned(self.request(text), attempt, snapshot=self.provider.snapshot,
                                 forecast=forecast, execute=self.provider.execute)

    def learn(self, writer, phase):
        scope = self.scope
        version = self.provider.version()
        message = event(self.schema, f"activate-{phase}", scope.revision, "policy_epoch", policy_version=version)
        scope.revision = append(writer, scope.name, message)["revision"]
        for point in (APPROVED.index("aaaa"), APPROVED.index("aaaaaaaa")):
            result = self.operate(writer, APPROVED[point], f"seed/{phase}/{point}")
            assert result["status"] == "completed" and result["policy_version"] == version
            scope.record(writer, "observe", policy_version=version, point=point, rejected=result["outcome"])
        probes = 0
        for i in range(12):
            plan = scope.plan(writer, "probe")
            if plan is None:
                break
            point = plan["point"]
            result = self.operate(writer, APPROVED[point], f"probe/{phase}/{i}")
            assert result["status"] == "completed" and result["policy_version"] == version
            scope.record(writer, "probe", policy_version=version, point=point, rejected=result["outcome"],
                         plan_sha256=plan["plan_sha256"])
            probes += 1
        assert probes > 0
        return probes

    def held(self, writer, phase):
        rows = [self.operate(writer, text, f"held/{phase}/{index}") for index, text in enumerate(REQUESTS[self.scope.name])]
        assert all(row["status"] == "completed" for row in rows), rows
        return rows

    def run(self, writer):
        probes = self.learn(writer, "first")
        prior = self.held(writer, "first")
        blocked = self.operate(writer, REQUESTS[self.scope.name][0], "in-flight", switch=True)
        assert blocked["status"] == "policy_changed" and blocked["attempt"] not in self.provider.completed
        abstained = self.held(writer, "unregistered")
        assert all(row["forecast"]["status"] == "abstained" for row in abstained), abstained
        after_probes = self.learn(writer, "second")
        current = self.held(writer, "second")
        expected = [row["outcome"] for row in current]
        assert expected == [row["outcome"] for row in abstained]
        prior_expected = [row["outcome"] for row in prior]
        assert sum(left != right for left, right in zip(prior_expected, expected, strict=True)) == 1

        def correct(rows):
            return sum(row["forecast"]["status"] == "predicted" and
                       int(row["forecast"]["probability"] >= .5) == row["outcome"] for row in rows)

        result = {"beforeCorrect": correct(prior), "afterCorrect": correct(current), "beforeOutcomes": prior_expected,
                  "afterOutcomes": expected, "beforeInterventions": probes, "afterInterventions": after_probes,
                  "unregisteredAbstentions": len(abstained), "inFlightBlocked": True}
        replay = [(row["forecast"]["attempt"], text, row["forecast"]["probability"])
                  for row, text in zip(current, REQUESTS[self.scope.name], strict=True) if "probability" in row["forecast"]]
        return result, replay


def run(checkpoint, weights):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="rtm-unicode-policy-epoch-")))
        tools = open_tools(stack)
        trials = (EpochTrial("http", ProviderSwitch(tools["utf8"], tools["normalized"])),
                  EpochTrial("mcp", ProviderSwitch(tools["codepoint"], tools["utf16"])))
        manifest, database = root / "cases.json", root / "ledger.sqlite3"
        manifest.write_text(json.dumps({"scopes": [trial.manifest() for trial in trials]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
                   "--versioned-execution-scope", "http", "--versioned-execution-scope", "mcp")
        reports, replays = {}, {}
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, _, writer):
            for trial in trials:
                reports[trial.scope.name], replays[trial.scope.name] = trial.run(writer)
            process.kill()
            assert process.wait(timeout=20) < 0
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, _, writer):
            for trial in trials:
                for attempt, text, truth in replays[trial.scope.name]:
                    result = trial.predict(writer, {"attempt": attempt, "forecast": trial.request(text),
                                                   "policy_version": trial.provider.version()})
                    assert result["probability"] == truth
    accepted = all(result["beforeCorrect"] == result["afterCorrect"] == 4 for result in reports.values())
    return {"run": 413, "accepted": accepted, "scopes": reports, "restoredForecasts": sum(map(len, replays.values())),
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    opts = parser.parse_args()
    print(json.dumps(run(opts.checkpoint, opts.weights), indent=2, allow_nan=False))
