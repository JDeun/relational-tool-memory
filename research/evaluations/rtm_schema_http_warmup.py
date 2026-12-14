import argparse
import json
from pathlib import Path
import signal
from time import monotonic, perf_counter

from rtm_model.qwen import PersistentRTM
from rtm_schema_http_load import live_cases
from rtm_schema_model_load import GRID, learn_schema
from rtm_schema_transports import http_endpoint, http_payload, mcp_endpoint, mcp_payload


def exercise(reader):
    cases, probes = {}, {}
    for name, endpoint, payload in (("bundle", http_endpoint, http_payload), ("parcel", mcp_endpoint, mcp_payload)):
        with endpoint() as (schema, execute, _):
            memory, _, _, queries = learn_schema(reader, schema, execute, payload)
            arguments = payload(*GRID[queries[0]], "first-http-request")
            truth = execute(arguments)
            cases[name] = (schema, memory)
            probes[name] = ({"payload": arguments, "context": {}, "schema_sha256": schema.digest}, truth)
    commits = []

    def counted(_layer, _inputs):
        commits.append(perf_counter())

    layer = reader.backbone.get_submodule(reader.bridge.layer_path)
    started = perf_counter()
    reports = {}
    with layer.register_forward_pre_hook(counted), live_cases(cases, prewarm=True) as client:
        startup_ms = (perf_counter() - started) * 1000
        forward_at_ready = len(commits)
        for name, (body, truth) in probes.items():
            request_at = perf_counter()
            status, answer = client.request("POST", f"/v2/schema-memories/{name}/forecast", body)
            elapsed = (perf_counter() - request_at) * 1000
            assert status == 200 and answer["status"] == "predicted"
            assert int(answer["probability"] >= 0.5) == truth
            reports[name] = {"firstRequestMs": elapsed, "predictedCorrectly": True}
    return {"httpStartupMs": startup_ms, "decodedAtReady": forward_at_ready, "totalBackboneForwards": len(commits),
            "scopes": reports}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(300)
    started = monotonic()
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="setup-224")
    observations = exercise(reader)
    passed = (observations["decodedAtReady"] == observations["totalBackboneForwards"] == 1
              and all(row["firstRequestMs"] <= 200 for row in observations["scopes"].values()))
    print(json.dumps({"run": 224, "seconds": monotonic() - started, "decision": "keep" if passed else "discard",
                      **observations}, indent=2))


if __name__ == "__main__":
    main()
