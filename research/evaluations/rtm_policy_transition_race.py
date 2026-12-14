"""Exercise in-flight provider calls and competing epoch writes on GB10."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Barrier, Event

from rtm_policy_bound_learning import Arm, score
from rtm_schema_optional_arguments import mcp, openapi
from rtm_schema_release import event, serve
from rtm_service.versioned_execution import execute_versioned


def transition(writer, changing, stable):
    hooks = changing.tool[6]
    old_version = hooks["snapshot"]()["policy_version"]
    forecasted = Barrier(5, timeout=15)
    resume = Event()
    held = changing.held
    pending = {amount: sha256(f"pending/{changing.name}/{amount}".encode()).hexdigest() for amount in held}

    def delayed(amount):
        def forecast(body):
            status, result = writer.request("POST", f"{changing.route}/versioned-forecast", body)
            assert status == 200 and result["status"] == "predicted" and result["policy_version"] == old_version, result
            forecasted.wait()
            assert resume.wait(15)
            return result

        return execute_versioned(changing.query(amount), pending[amount],
            snapshot=lambda _: {"policy_version": old_version, "measurements": {}}, forecast=forecast,
            execute=lambda body, version, attempt: hooks["execute"](body["payload"], version, attempt))

    def activate(index):
        entry = event(changing.schema, f"concurrent-epoch-{index}", changing.revision, "policy_epoch", policy_version=version)
        return writer.request("POST", f"{changing.route}/events", entry)

    with ThreadPoolExecutor(max_workers=8) as pool:
        inflight = [pool.submit(delayed, amount) for amount in held]
        try:
            forecasted.wait()
            assert changing.tool[3](8, False) == {"configured": True}
            version = hooks["snapshot"]()["policy_version"]
            assert version != old_version
            untouched = pool.submit(stable.outcomes, writer, f"stable-while-{changing.name}-unknown")
            restarted = score(changing.outcomes(writer, "before-concurrent-activation"))
            assert restarted["predicted"] == 0, restarted
            replies = list(pool.map(activate, range(2)))
            assert sorted(code for code, _ in replies) == [201, 409], replies
            assert next(body for code, body in replies if code == 409)["error"] == "stale_revision"
            changing.revision += 1
            control = score(untouched.result(timeout=15))
        finally:
            resume.set()
        conflicts = [future.result(timeout=15) for future in inflight]
    assert all(row["status"] == "policy_changed" and "forecast" not in row and row["policy_version"] == version
               and hooks["lookup"](row["attempt"]) is None for row in conflicts), conflicts
    assert control["predicted"] == control["attempts"] and control["wrong"] == 0, control

    _, probes = changing.learn(writer, "concurrent-successor")
    finished = changing.outcomes(writer, "after-concurrent-activation")
    result = score(finished)
    missing = [amount for amount, outcome in zip(held, finished, strict=True) if "probability" not in outcome["forecast"]]
    assert result["wrong"] == 0 and missing == ([7] if changing.name == "mcp" else []), (result, missing)
    return {"inFlightBlocked": len(conflicts), "beforeActivation": restarted,
            "otherScope": control, "writesAccepted": 1, "realInterventions": len(probes),
            "afterLearning": result, "abstainedInputs": missing}


def run(checkpoint, weights):
    with TemporaryDirectory(prefix="rtm-policy-race-") as temp, openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = (Arm("openapi", http, bound=True), Arm("mcp", parcel, bound=True))
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        args = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest,
                *(arg for arm in arms for arg in ("--versioned-execution-scope", arm.name)))
        with serve(root, args, root / "state.sqlite3", viewer, executor, startup_timeout=180) as (_, _, writer):
            for arm in arms:
                assert arm.tool[3](3, False) == {"configured": True}
                arm.activate(writer, arm.tool[6]["snapshot"]()["policy_version"])
                arm.learn(writer, "initial")
            results = {}
            for changing, stable in (arms, arms[::-1]):
                control = score(stable.outcomes(writer, f"stable-before-{changing.name}"))
                assert control["predicted"] == control["attempts"] and control["wrong"] == 0, control
                result = transition(writer, changing, stable)
                assert result["otherScope"] == control, result
                results[changing.name] = {**result, "otherScopeBefore": control}
    return {"run": 402, "accepted": True, "results": results, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    opts = parser.parse_args()
    print(json.dumps(run(opts.checkpoint, opts.weights), indent=2))
