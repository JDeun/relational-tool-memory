"""Test whether selecting approval conditions identifies parser structure faster."""

import argparse
import gzip
import json
import sys
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Literal

import numpy as np
import rtm_approval_decision_risk as decision
import rtm_clean_input_admission as geometry
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision
import rtm_signed_stage_cause_diagnostic as signed
import rtm_staged_relation_prior as memory
import torch
from pydantic import Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import (
    ToolProtocolError,
    stage_receipt,
    stage_signature_payload,
    verify_stage_signatures,
)

RUN = 607
NAMESPACE = "rtm/607/active-approval-context"
DECISION_RUN = 608
DECISION_NAMESPACE = "rtm/608/approval-paired-predictive-risk"
REPLICATION_RUN = 613
REPLICATION_NAMESPACE = "rtm/613/approval-support-holdout"
DECISION_NAMESPACES = (DECISION_NAMESPACE, REPLICATION_NAMESPACE)
COVERAGE_NAMESPACE = "rtm/614/approval-state-coverage"
FITTED_SUPPORT_NAMESPACE = "rtm/617/inferred-parser-support"
VERSION = "parser-v4"
STRATEGIES = ("learnedActive", "learnedCycle", "learnedFixed", "directActive", "directCycle", "directFixed")
DECISION_STRATEGIES = ("learnedRiskPair", "learnedInfoPair", "learnedRiskSingle", "directRiskPair", "directInfoPair", "directRiskSingle")
COVERAGE_STRATEGIES = ("legacyRiskPair", "diverseRiskPair", "supportInfoPair", "seededDiversePair")
CALIBRATION_STRATEGIES = ({key: DECISION_STRATEGIES for key in DECISION_NAMESPACES}
                          | {key: COVERAGE_STRATEGIES for key in (COVERAGE_NAMESPACE, FITTED_SUPPORT_NAMESPACE)})
PANELS = tuple(f"{support}/{change}" for support in ("familiar", "novel") for change in revision.PANELS)
PROBES = 8
HELD_PER_SCOPE = 64
CALIBRATION_CASES = len(PANELS) * 2 * PROBES
END = CALIBRATION_CASES + len(PANELS) * HELD_PER_SCOPE
APPROVAL_STEPS = [f"approval-{point}" for point in range(4)]
REBIND = revision.TRANSFORMS.index(((1, 0, 2, 3), 0))


class Request(local.Request):
    episode: int = Field(ge=0, lt=END)
    phase: Literal["approvalContext", "initial", "current", "preview", "outcome"]
    scope_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    gate: int = Field(ge=0, le=15)
    policy_instance: int | None = Field(default=None, ge=0, lt=END)
    strategy: Literal["learnedActive", "learnedCycle", "learnedFixed", "directActive", "directCycle", "directFixed",
                      "learnedRiskPair", "learnedInfoPair", "learnedRiskSingle", "directRiskPair", "directInfoPair",
                      "directRiskSingle", "legacyRiskPair", "diverseRiskPair", "supportInfoPair", "seededDiversePair", "held"]


API = {"openapi": "3.1.0", "info": {"title": "Approval-controlled parser intervention", "version": "1"},
       "paths": {routes.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Request.model_json_schema()}}}}}}}


def coordinates(episode):
    if episode < CALIBRATION_CASES:
        group, slot = divmod(episode, 2 * PROBES)
        branch, site = divmod(slot, PROBES)
        return group, branch, site, site % 3
    group, site = divmod(episode - CALIBRATION_CASES, HELD_PER_SCOPE)
    return group, site % 2, site, 3 + site // 2 % 4


def transport(episode):
    _, _, site, _ = coordinates(episode)
    return stage.TRANSPORTS[(site if episode < CALIBRATION_CASES else site // 8) % 2]


def scope(group, namespace=NAMESPACE):
    return sha256(f"{namespace}/scope/{group}".encode()).hexdigest()[:16]


@cache
def world(episode, gate=0, *, namespace=NAMESPACE):
    group, branch, _, tool = coordinates(episode)
    generator = Random(f"{namespace}/physical/{episode}/{gate}")
    gate = gate or generator.choice(tuple(local.catalog()))
    allowed = local.catalog()[gate][group // len(revision.PANELS)]
    change = group % len(revision.PANELS)
    parsers = []
    for path in (0, 1):
        mask = generator.choices(allowed, weights=[local.weight(gate, candidate, path) for candidate in allowed])[0]
        if change == 0:
            parsers.append(mask)
        elif change == 1:
            parsers.append(mask ^ 15)
        elif change == 2:
            parsers.append(revision.transform(mask, (1, 0, 2, 3), 0))
        else:
            parsers.append(generator.choice(allowed))
    query = generator.choice([point for point in range(4) if gate & (1 << point)])
    siblings = tuple(generator.sample([point for point in range(4) if point != query], 3))
    overrides = generator.randrange(16)
    advertised = branch ^ int(bool(overrides & (1 << query)))
    return routes.Policy(PANELS[group], gate, tuple(parsers), advertised, overrides, query, siblings, tool)


def approval_packet(role, request, evidence_scope, namespace):
    digest, plan, _, _ = signed.context(role, request, namespace)
    gate = request["gate"]
    actual = [int(not geometry.admission(bool(gate & (1 << point)))) for point in range(4)]
    packet = {"point": request["profile"], "executed_steps": APPROVAL_STEPS,
              "executed_transitions": [[name, before, after] for name, before, after in
                                       zip(APPROVAL_STEPS, [0, *actual[:-1]], actual, strict=True)],
              "receipt": {"attempt": plan, "scope": evidence_scope, "request_sha256": digest,
                          "policy_version": VERSION, "outcome": 0, "status": "completed"}}
    packet["signature"] = signed.signer(role, namespace).sign(stage_signature_payload(packet, plan)).hex()
    return packet


def provider(role, *, namespace=NAMESPACE, parser_executor=local.parse, calibration_strategies=None, **request):
    episode, phase, point = (request[key] for key in ("episode", "phase", "profile"))
    group, branch, _, _ = coordinates(episode)
    expected = scope(group, namespace)
    if expected != request["scope_id"] or role != transport(episode):
        raise ToolProtocolError("This workload does not match the registered calibration scope and transport.")
    evidence_scope = f"{role}-{expected}"
    control = request["strategy"]
    gate = request["gate"]
    paired = CALIBRATION_STRATEGIES.get(namespace) if calibration_strategies is None else calibration_strategies
    compiled = STRATEGIES if paired is None else paired
    if episode < CALIBRATION_CASES:
        if control not in compiled or gate not in local.catalog() or request["path"] != branch:
            raise ToolProtocolError("Calibration requires an approved approval condition, strategy and route.")
        if phase == "approvalContext":
            return approval_packet(role, request, evidence_scope, namespace)
        if phase != "preview":
            raise ToolProtocolError("Calibration permits approval diagnostics and parser previews only.")
    elif control != "held" or gate or phase == "approvalContext" or (
            phase == "preview" and (point == world(episode, namespace=namespace).query or request["path"] != branch)) or (
            phase != "preview" and request["path"] != -1):
        raise ToolProtocolError("Evaluation must use the sealed approval condition and a non-query preview.")
    case = policy_instance(episode, control)
    if paired is not None and request.get("policy_instance") != case:
        raise ToolProtocolError("The diagnostic does not match the policy instance registered for this check.")
    return routes.provider(role, case_world=lambda _: world(case, gate, namespace=namespace), namespace=namespace, stable_input=True,
                           evidence_scope=evidence_scope, parser_executor=parser_executor, policy_version=VERSION, **request)


def observe_approval(role, request, packet, evidence_scope, namespace):
    digest, plan, _, _ = signed.context(role, request, namespace)
    stage_receipt(packet, request["profile"], VERSION, scope=evidence_scope, request_sha256=digest)
    if packet["receipt"]["attempt"] != plan or packet["executed_steps"] != APPROVAL_STEPS:
        raise ToolProtocolError("The approval witness lacks its approved diagnostic planning stages.")
    verify_stage_signatures((packet,), plan, signed.signer(role, namespace).public_key().public_bytes_raw().hex())
    gate = sum(entry[2] << pos for pos, entry in enumerate(packet["executed_transitions"]))
    if gate != request["gate"]:
        raise ToolProtocolError("The observed approval context does not match the approved intervention.")
    return {"request": request, "packet": packet, "gate": gate}


def policy_instance(episode, strategy):
    if episode < CALIBRATION_CASES and strategy.endswith("Pair"):
        return episode - episode % 2
    return episode


def capture(calls, episode, phase, point, sequence, *, path=-1, gate=0, strategy="held", namespace=NAMESPACE,
            paired_calibration=False):
    group = coordinates(episode)[0]
    identity, role = scope(group, namespace), transport(episode)
    request = {"episode": episode, "scope_id": identity, "phase": phase, "profile": point, "sequence": sequence,
               "path": path, "gate": gate, "strategy": strategy}
    if paired_calibration or namespace in CALIBRATION_STRATEGIES:
        request["policy_instance"] = policy_instance(episode, strategy)
    packet = calls[role](request)
    evidence_scope = f"{role}-{identity}"
    if phase == "approvalContext":
        return observe_approval(role, request, packet, evidence_scope, namespace)
    return routes.observe(role, request, packet, namespace=namespace, policy_version=VERSION, evidence_scope=evidence_scope)


def entropy(p):
    bounded = np.clip(p, 1e-15, 1 - 1e-15)
    return -bounded * np.log2(bounded) - (1 - bounded) * np.log2(1 - bounded)


def mutual_information(posterior, probabilities):
    marginal = posterior @ probabilities
    return np.maximum(0., entropy(marginal) - posterior @ entropy(probabilities))


def prior_weights():
    return np.array([1 / 4 if order == revision.IDENTITY else 3 / (8 * 46)
                     for order, _ in revision.TRANSFORMS] + [1 / 8])


def calibration_source(path):
    source = json.loads(path.read_text())["models"]
    return {branch: {key: np.asarray(source[f"{local.VERSIONS[0]}/{branch}"][key]) for key in ("forecastTrained", "versionedDirect")}
            for branch in (0, 1)}


def fitted(states, endpoints):
    fits = {}
    for (name, branch), choices in states.items():
        decisions = {strategy: posterior.tolist() for strategy, (posterior, _) in choices.items()}
        distributions = {strategy: (posterior[:, None, None] * variants).sum(axis=0) for strategy, (posterior, variants) in choices.items()}
        distributions.update(resetDirect=local.direct(endpoints[name, branch]), uniform=np.full((16, 16), 1 / 16))
        fits[name, branch] = (decisions, distributions)
    return fits


def learn(calls, source):
    models = calibration_source(source)
    states, endpoints, rows = {}, {}, []
    gates = tuple(local.catalog())
    for group, panel in enumerate(PANELS):
        name = scope(group)
        for branch in (0, 1):
            states[name, branch] = {}
            endpoints[name, branch] = []
            fixed_order = Random(f"{NAMESPACE}/cycle/{group}/{branch}").sample(gates, len(gates))
            for strategy in STRATEGIES:
                learned = strategy.startswith("learned")
                base = models[branch]["forecastTrained" if learned else "versionedDirect"]
                variants = revision.transform_models(base)
                posterior = prior_weights()
                for slot in range(PROBES):
                    episode = (group * 2 + branch) * PROBES + slot
                    if strategy.endswith("Active"):
                        allowed = gates
                    else:
                        allowed = (fixed_order[slot],) if strategy.endswith("Cycle") else (15,)
                    probabilities = variants[:, allowed, :] @ memory.CELLS
                    info = mutual_information(posterior, probabilities.reshape(len(posterior), -1))
                    chosen = max(range(len(info)), key=lambda i: (round(float(info[i]), 12), -i))
                    gate, point = allowed[chosen // 4], chosen % 4
                    proof = capture(calls, episode, "approvalContext", point, 10, path=branch, gate=gate, strategy=strategy)
                    check = capture(calls, episode, "preview", point, 20, path=branch, gate=gate, strategy=strategy)
                    bit = check["values"]["parser"]
                    likelihood = variants[:, gate, :] @ memory.CELLS[:, point]
                    posterior *= likelihood if bit else 1 - likelihood
                    posterior /= posterior.sum()
                    if strategy == "directActive":
                        endpoints[name, branch].append((proof["gate"], 1 << point, bit << point))
                    rows.append({"episode": episode, "scope": name, "panel": panel, "branch": branch, "strategy": strategy,
                                 "approval": proof, "parser": check, "expectedInformation": float(info[chosen])})
                states[name, branch][strategy] = (posterior, variants)
    return fitted(states, endpoints), rows


def learn_risk(calls, source, namespace=DECISION_NAMESPACE):
    models = calibration_source(source)
    states, endpoints, rows = {}, {}, []
    gates = tuple(local.catalog())
    variants, plans, grids = {}, {}, {}
    validation = 0.
    for branch, parent in models.items():
        for label, model in parent.items():
            key = branch, label
            variants[key] = revision.transform_models(model)
            grids[key] = decision.projections(variants[key], gates)
            for count in (1, 2):
                plans[key, count] = decision.actions(variants[key], gates, count)
                validation = max(validation, decision.validate(prior_weights(), plans[key, count][1], grids[key]))
    for group, panel in enumerate(PANELS):
        name = scope(group, namespace)
        for branch in (0, 1):
            states[name, branch] = {}
            endpoints[name, branch] = []
            for strategy in DECISION_STRATEGIES:
                key = branch, "forecastTrained" if strategy.startswith("learned") else "versionedDirect"
                count = 2 if strategy.endswith("Pair") else 1
                allowed, outcomes = plans[key, count]
                posterior = prior_weights()
                for slot in range(0, PROBES, count):
                    if "Risk" in strategy:
                        utility = decision.risk_gain(posterior, outcomes, grids[key])
                    else:
                        utility = decision.information(posterior, outcomes)
                    chosen = max(range(len(utility)), key=lambda i: (round(float(utility[i]), 12), -i))
                    gate, points = allowed[chosen]
                    result = 0
                    seen, mask = 0, 0
                    receipts = []
                    for index, point in enumerate(points):
                        episode = (group * 2 + branch) * PROBES + slot + index
                        read = partial(capture, calls, episode, path=branch, gate=gate, strategy=strategy,
                                       namespace=namespace)
                        proof = read("approvalContext", point, 10)
                        check = read("preview", point, 20)
                        bit = check["values"]["parser"]
                        result |= bit << index
                        seen |= bit << point
                        mask |= 1 << point
                        receipts.append({"episode": episode, "approval": proof, "parser": check})
                    if strategy == "directRiskPair":
                        endpoints[name, branch].append((gate, mask, seen))
                    posterior *= outcomes[:, chosen, result]
                    posterior /= posterior.sum()
                    rows.append({"scope": name, "panel": panel, "branch": branch, "strategy": strategy,
                                 "expectedGain": float(utility[chosen]), "interventions": receipts})
                states[name, branch][strategy] = (posterior, variants[key])
    return fitted(states, endpoints), rows, validation


def probabilities(row, models, preview):
    witness = row["effective"]
    branch = witness["values"]["dispatch"]
    assert preview["values"]["preview-dispatch"] == branch
    state = local.observed_state(row, preview)
    return {arm: memory.probability(prior, state, row["query"]) for arm, prior in models.items()}


def evaluate(calls, source, release, *, namespace=NAMESPACE):
    predictive = namespace in DECISION_NAMESPACES
    if predictive:
        fits, evidence, validation = learn_risk(calls, source, namespace)
        strategies = DECISION_STRATEGIES
    else:
        fits, evidence = learn(calls, source)
        strategies = STRATEGIES
    capture_case = partial(capture, namespace=namespace)
    held_prefix = partial(local.prefix, case_world=partial(world, namespace=namespace), capture_case=capture_case, role_for=transport)
    held_outcome = partial(local.outcome, capture_case=capture_case)
    summaries = {}
    for group, panel in enumerate(PANELS):
        name = scope(group, namespace)
        change = group % len(revision.PANELS)
        truth = (0, 1, REBIND, len(revision.TRANSFORMS))[change]
        summaries[panel] = {}
        for strategy in strategies:
            probabilities_at_truth = [fits[name, branch][0][strategy][truth] for branch in (0, 1)]
            gates_per_scope = []
            for branch in (0, 1):
                matching = [row for row in evidence if row["scope"] == name and row["strategy"] == strategy and row["branch"] == branch]
                interventions = ([item for row in matching for item in row["interventions"]] if predictive else matching)
                gates_per_scope.append({row["approval"]["gate"] for row in interventions})
            summaries[panel][strategy] = {"trueHypothesisMass": probabilities_at_truth,
                                          "approvalStateCounts": [len(gates) for gates in gates_per_scope]}
    rows = []
    for episode in range(CALIBRATION_CASES, END):
        row = held_prefix(calls, episode)
        witness = row["effective"]
        key = witness["request"]["scope_id"], witness["values"]["dispatch"]
        row["p"] = probabilities(row, fits[key][1], row["preview"])
        rows.append(row)
    seal = grouped.seal(rows)
    for row in rows:
        row["actual"] = held_outcome(calls, row)
        episode = row["episode"]
        if episode % 8 == (episode // 8) % 8:
            preview = row["preview"]
            branch = preview["values"]["preview-dispatch"]
            key = row["effective"]["request"]["scope_id"], branch
            repeat = capture_case(calls, episode, "preview", preview["request"]["profile"], 80, path=branch)
            assert repeat["values"] == preview["values"] and probabilities(row, fits[key][1], repeat) == row["p"]
            row["correction"] = repeat
    assert seal == grouped.seal([{key: value for key, value in row.items() if key not in ("actual", "correction")} for row in rows])
    arms = (*strategies, "resetDirect", "uniform")
    result = {"run": DECISION_RUN if predictive else RUN, "release": release, "forecastSeal": seal,
              "calibrationSeal": grouped.seal(evidence), "sourceSha256": sha256(source.read_bytes()).hexdigest(),
              "calibration": evidence, "hypotheses": summaries,
              "summary": local.summarize(rows, panels=PANELS, arms=arms), "rows": rows}
    if predictive:
        result["riskIdentityMaximumError"] = validation
    if namespace == REPLICATION_NAMESPACE:
        result.update(run=REPLICATION_RUN, namespace=namespace)
    return result


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    design = parser.add_mutually_exclusive_group()
    design.add_argument("--decision", action="store_true")
    design.add_argument("--replicate", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    namespace = REPLICATION_NAMESPACE if args.replicate else DECISION_NAMESPACE if args.decision else NAMESPACE
    if args.stdio:
        grouped.stdio(partial(provider, "mcp", namespace=namespace), name="Approval-conditional parser witness",
                      structured=True, payload_model=Request)
        return
    if args.audit:
        archive = stage.load_archive(args.audit)
        namespace = {RUN: NAMESPACE, DECISION_RUN: DECISION_NAMESPACE, REPLICATION_RUN: REPLICATION_NAMESPACE}[archive["run"]]
        calls = {role: (lambda request, role=role: provider(role, namespace=namespace, **request)) for role in stage.TRANSPORTS}
        result = evaluate(calls, args.source, archive["release"], namespace=namespace)
        assert json.loads(json.dumps(result)) == archive
        print(json.dumps({"rows": len(result["rows"]), "seal": result["forecastSeal"]}))
        return
    arguments = {DECISION_NAMESPACE: ("--decision",), REPLICATION_NAMESPACE: ("--replicate",)}
    with (persistent_http_tool(publication=API, provider=partial(provider, "openapi", namespace=namespace), endpoint=routes.ROUTE) as http,
          grouped.mcp_tool(__file__, arguments=arguments.get(namespace, ()), structured=True) as mcp):
        result = evaluate({"openapi": http, "mcp": mcp}, args.source, args.release, namespace=namespace)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
