"""Use a signed executed-stage trace to distinguish causal tool policies."""

import argparse
import gzip
import json
import sys
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import rtm_clean_input_admission as memory
import rtm_grouped_memory_training as grouped
import rtm_stage_cause_diagnostic as trial
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import (
    request_identity,
    stage_measurement_value,
    stage_receipt,
    stage_signature_payload,
    verify_stage_signatures,
)

RUN = 592
NAMESPACE = "rtm/592/signed-stage/isolated-fixture"
ARMS = ("finalOnly", "stagesOnly", "inspectFromFinal", "inspectFromStages", "uniformStages", "separateStages",
        "uniformWithInspection", "separateWithInspection", "heldReference")
STAGE = {"stage": "approval", "projection": "after"}
transports = ("openapi", "mcp")
world = partial(trial.world, namespace=NAMESPACE)


@cache
def signer(transport, namespace=NAMESPACE):
    # Fixture-only keys make the trace audit reproducible on a separate host.
    return Ed25519PrivateKey.from_private_bytes(sha256(f"{namespace}/fixture-key/{transport}".encode()).digest())


def context(transport, request, namespace=NAMESPACE):
    digest = request_identity(request, {})
    plan = sha256(f"{namespace}/plan/{transport}/{digest}".encode()).hexdigest()
    policy = "preview-with-approval" if request["phase"] == "initial" else "preview-parser"
    return digest, plan, policy, f"{transport}-{request['episode']}"


def provider(transport, *, case_world=world, namespace=NAMESPACE, parser_executor=grouped.native, **request):
    episode, point, phase, sequence = (request[name] for name in ("episode", "profile", "phase", "sequence"))
    _, word, kind, _, _ = case_world(episode)
    approval = 0
    transitions = []
    if phase == "initial":
        approval = int(not memory.admission(bool((word >> point) & 1)))
        transitions.append(["approval", 0, approval])
    if not approval:
        outcome = parser_executor(kind, bool((word >> (4 + point)) & 1), True, episode * 256 + sequence)
        transitions.append(["parser", 0, outcome])
    digest, plan, policy, scope = context(transport, request, namespace)
    packet = {"point": point, "executed_steps": [step for step, _, _ in transitions], "executed_transitions": transitions,
              "receipt": {"attempt": plan, "scope": scope, "request_sha256": digest, "policy_version": policy,
                          "outcome": 0, "status": "completed"}}
    return {**packet, "signature": signer(transport, namespace).sign(stage_signature_payload(packet, plan)).hex()}


def take(call, transport, episode, profile, phase, sequence, *, namespace=NAMESPACE):
    request = {"episode": episode, "profile": profile, "phase": phase, "sequence": sequence}
    packet = call(request)
    return verify_packet(transport, request, packet, namespace=namespace)


def verify_packet(transport, request, packet, *, namespace=NAMESPACE):
    profile, phase = request["profile"], request["phase"]
    digest, plan, policy, scope = context(transport, request, namespace)
    stage_receipt(packet, profile, policy, scope=scope, request_sha256=digest)
    assert packet["receipt"]["attempt"] == plan
    verify_stage_signatures((packet,), plan, signer(transport, namespace).public_key().public_bytes_raw().hex())
    steps, values = packet["executed_steps"], packet["executed_transitions"]
    if phase == "initial":
        approval = stage_measurement_value(packet, profile, policy, scope=scope, request_sha256=digest, settings=STAGE)
        assert steps == (["approval"] if approval else ["approval", "parser"])
    else:
        assert steps == ["parser"]
    return {"request": request, "packet": packet, "rejected": values[-1][-1],
            **({"approval": approval} if phase == "initial" else {})}


def interpret(priors, oracle, ordinary, stages, final_pick, stage_pick, diagnostics, query):
    joint = priors["jointMemory"]
    chosen_final = (final_pick, diagnostics[final_pick]["rejected"])
    chosen_stage = (stage_pick, diagnostics[stage_pick]["rejected"])
    return {"finalOnly": trial.revised(joint, ordinary, None, query),
            "stagesOnly": trial.revised(joint, ordinary, None, query, stages=stages),
            "inspectFromFinal": trial.revised(joint, ordinary, chosen_final, query),
            "inspectFromStages": trial.revised(joint, ordinary, chosen_stage, query, stages=stages),
            "uniformStages": trial.revised(priors["uniform"], ordinary, None, query, stages=stages),
            "separateStages": trial.revised(priors["separateLanes"], ordinary, None, query, stages=stages),
            "uniformWithInspection": trial.revised(priors["uniform"], ordinary, chosen_stage, query, stages=stages),
            "separateWithInspection": trial.revised(priors["separateLanes"], ordinary, chosen_stage, query, stages=stages),
            "heldReference": trial.revised(oracle, ordinary, chosen_stage, query, stages=stages)}


def summarize(rows):
    report = {}
    for group in ("all", *memory.COHORTS):
        subset = [row for row in rows if group in ("all", row["cohort"])]
        scores = {arm: [((.5 if (value := row["predictions"][arm]) is None else value) - row["outcome"]["rejected"]) ** 2
                        for row in subset] for arm in ARMS}
        pairs = (("stagesOnly", "finalOnly"), ("inspectFromStages", "inspectFromFinal"), ("inspectFromStages", "stagesOnly"),
                 ("stagesOnly", "uniformStages"), ("stagesOnly", "separateStages"),
                 ("inspectFromStages", "uniformWithInspection"), ("inspectFromStages", "separateWithInspection"))
        comparisons = {}
        for candidate, control in pairs:
            delta = [a - b for a, b in zip(scores[control], scores[candidate], strict=True)]
            comparisons[f"{candidate}Over{control[0].upper()}{control[1:]}"] = {
                "gain": mean(delta), "interval": grouped.confidence_interval(delta)}
        report[group] = {"policies": len(subset), "brier": {arm: mean(values) for arm, values in scores.items()},
                         "comparisons": comparisons, "changedChoice": sum(row["finalPick"] != row["stagePick"] for row in subset),
                         "approvalStops": sum(packet["approval"] for row in subset for packet in row["initial"]),
                         "inspectedRequests": sum(len(row["inspections"]) for row in subset)}
    return report


def evaluate(path, calls, release):
    priors = memory.priors(path)
    rows = []
    key_digests = {transport: sha256(signer(transport).public_key().public_bytes_raw()).hexdigest() for transport in transports}
    for episode in range(memory.PER_COHORT * len(memory.COHORTS)):
        name, _, tool, query, _ = world(episode)
        transport = transports[(episode // len(grouped.TOOLS)) % 2]
        capture = partial(take, calls[transport], transport, episode)
        initial = [capture(point, "initial", point) for point in range(4)]
        ordinary = [packet["rejected"] for packet in initial]
        stages = [packet["approval"] for packet in initial]
        final_pick, _ = trial.plan(priors["jointMemory"], ordinary, query)
        stage_pick, _ = trial.plan(priors["jointMemory"], ordinary, query, stages=stages)
        plan = grouped.seal({"initial": initial, "finalPick": final_pick, "stagePick": stage_pick, "query": query})
        diagnostics = {point: capture(point, "inspection", 16 + index)
                       for index, point in enumerate(sorted({final_pick, stage_pick}))}
        oracle = np.isin(memory.WORDS, memory.structure()[name]["held"]).astype(float)
        oracle /= oracle.sum()
        predicted = interpret(priors, oracle, ordinary, stages, final_pick, stage_pick, diagnostics, query)
        row = {"episode": episode, "cohort": name, "transport": transport, "tool": grouped.TOOLS[tool],
               "initial": initial, "inspections": diagnostics, "query": query, "planSeal": plan, "finalPick": final_pick,
               "stagePick": stage_pick, "predictions": predicted}
        if episode % 8 == 0:
            point = 3
            wrong = [*stages[:point], 1 - stages[point]]
            changed = interpret(priors, oracle, ordinary, wrong, final_pick, stage_pick, diagnostics, query)
            correction = capture(point, "initial", 80)
            repaired = [*stages[:point], correction["approval"]]
            assert correction["rejected"] == ordinary[point]
            assert interpret(priors, oracle, ordinary, repaired, final_pick, stage_pick, diagnostics, query) == predicted
            row["correction"] = correction
            row["changedOnIncorrectReading"] = changed["stagesOnly"] != predicted["stagesOnly"]
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        transport = row["transport"]
        row["outcome"] = take(calls[transport], transport, row["episode"], row["query"], "revised", 100)
    assert seal == grouped.seal([{key: value for key, value in row.items() if key != "outcome"} for row in rows])
    return {"run": RUN, "release": release, "priorSha256": sha256(path.read_bytes()).hexdigest(),
            "verifierKeySha256": key_digests, "forecastSeal": seal, "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--stdio", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(partial(provider, "mcp"), name="Signed validation stages", structured=True, payload_model=trial.Request)
    elif args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            archived = json.load(handle)
        calls = {transport: (lambda request, role=transport: provider(role, **request)) for transport in transports}
        result = evaluate(args.prior, calls, archived["release"])
        assert json.loads(json.dumps(result)) == archived
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
    else:
        with (persistent_http_tool(publication=trial.API, provider=partial(provider, "openapi"), endpoint=trial.ROUTE) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            result = evaluate(args.prior, {"openapi": http, "mcp": mcp}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
            handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
