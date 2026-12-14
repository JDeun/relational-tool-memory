"""Exercise a semantic provider policy change before the forecast begins."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from rtm_service.versioned_execution import execute_versioned
from rtm_schema_optional_arguments import mcp, openapi, request_payload
from rtm_schema_release import API, append, event, serve


GRID = (0, 2, 3, 4, 6, 8, 9, 10, 12)
HELD = (1, 5, 7, 11)


class Arm:
    def __init__(self, name, tool):
        self.name, self.tool = name, tool
        self.schema = tool[0]
        self.route = f"{API}/{name}"
        self.revision = 0

    def payload(self, amount):
        return request_payload(self.name, amount, 2, numeric=True)

    def manifest(self):
        return {"name": self.name, "schema": self.schema.document, "compound": False, "bounded_forecast": True,
                "presence_paths": [self.tool[2]], "optional_integer_paths": [self.tool[2]],
                "points": [{"payload": self.payload(amount), "context": {}} for amount in GRID]}

    def execute(self, writer, amount, identity):
        hooks = self.tool[6]
        attempt = sha256(f"{self.name}/{identity}".encode()).hexdigest()
        query = {"payload": self.payload(amount), "context": {}, "schema_sha256": self.schema.digest}

        def snapshot(_):
            return {**hooks["snapshot"](), "measurements": {}}

        def forecast(body):
            status, response = writer.request("POST", f"{self.route}/versioned-forecast", body)
            assert status == 200, (status, response)
            return response

        result = execute_versioned(query, attempt, snapshot=snapshot, forecast=forecast,
                                   execute=lambda body, version, key: hooks["execute"](body["payload"], version, key))
        assert result["status"] == "completed", result
        return result

    def record(self, writer, result, point, kind, **details):
        entry = event(self.schema, f"evidence-{self.revision}", self.revision, kind,
                      point=point, rejected=result["outcome"], **details)
        self.revision = append(writer, self.name, entry)["revision"]

    def learn(self, writer, epoch):
        for point in (0, len(GRID)-1):
            observed = self.execute(writer, GRID[point], f"seed/{epoch}/{point}")
            self.record(writer, observed, point, "observe")
        probes = 0
        for index in range(len(GRID)):
            status, response = writer.request("GET", f"{self.route}/probe")
            assert status == 200 and response["revision"] == self.revision, response
            plan = response["plan"]
            if plan is None:
                break
            point = plan["point"]
            observed = self.execute(writer, GRID[point], f"probe/{epoch}/{index}")
            self.record(writer, observed, point, "probe", plan_sha256=plan["plan_sha256"])
            probes += 1
        assert probes > 0
        return probes

    def outcomes(self, writer, label):
        return [self.execute(writer, amount, f"held/{label}/{amount}") for amount in HELD]


def score(rows):
    probabilities = [row["forecast"].get("probability") for row in rows]
    labels = [row["outcome"] for row in rows]
    return {"attempts": len(rows), "predicted": sum(p is not None for p in probabilities),
            "wrong": sum(p is not None and int(p >= .5) != truth for p, truth in zip(probabilities, labels, strict=True)),
            "versions": sorted({row["policy_version"] for row in rows})}


def run(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-policy-bound-learning-") as temp, openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = (Arm("openapi", http), Arm("mcp", parcel))
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms]}))
        reader, writer = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(reader)
        (root / "executor").write_text(writer)
        args = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
                *(arg for arm in arms for arg in ("--versioned-execution-scope", arm.name)))
        results = {}
        with serve(root, args, root / "schema.sqlite", reader, writer, startup_timeout=180) as (_, _, client):
            for arm in arms:
                assert arm.tool[3](3, False) == {"configured": True}
                probes = arm.learn(client, "initial")
                before = score(arm.outcomes(client, "before"))
                assert before["predicted"] == len(HELD) and before["wrong"] == 0, before
                assert arm.tool[3](8, False) == {"configured": True}
                after = score(arm.outcomes(client, "after"))
                assert before["versions"] != after["versions"] and after["wrong"] >= 2, (before, after)
                results[arm.name] = {"initial": before, "afterPolicyChange": after, "initialProbes": probes}
        return {"run": 398, "reproduced": True, "results": results, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2))
