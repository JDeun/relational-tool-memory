"""Compare approval-state coverage and targeted structure discovery at equal call cost."""

import argparse
import gzip
import json
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_approval_decision_risk as decision
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision
import torch
from rtm_matched_route_revalidation import persistent_http_tool

RUN = 614
NAMESPACE = experiment.COVERAGE_NAMESPACE
REPLICATION_RUN = 617
REPLICATION_NAMESPACE = experiment.FITTED_SUPPORT_NAMESPACE
NAMESPACES = {RUN: NAMESPACE, REPLICATION_RUN: REPLICATION_NAMESPACE}
STRATEGIES = experiment.COVERAGE_STRATEGIES
BASELINE, DIVERSE, TARGET, FIXED = STRATEGIES


def support_information(prior, outcomes):
    family = len(experiment.prior_weights())
    novel = np.arange(len(prior)) // family == 1
    branches = (~novel, novel)
    mass = np.array([prior[group].sum() for group in branches])
    conditional = np.stack([np.einsum("h,hao->ao", prior[group], outcomes[group]) / weight
                            for group, weight in zip(branches, mass, strict=True)])
    gain = decision.information(mass, conditional)
    assert np.isclose(mass.sum(), 1.) and gain.max() <= experiment.entropy(mass[1]) + 1e-12
    return gain


def collect(calls, source, namespace, capture, *, strategies=STRATEGIES):
    gates = tuple(local.catalog())
    learned = {route: column["forecastTrained"] for route, column in source.items()}
    old = {route: revision.transform_models(array) for route, array in learned.items()}
    extended, extended_prior = support.support_models(learned)
    legacy_prior = experiment.prior_weights()
    old_action = {route: decision.actions(array, gates, 2) for route, array in old.items()}
    old_design = {route: decision.projections(array, gates) for route, array in old.items()}
    extended_action = {route: decision.actions(array, gates, 2) for route, array in extended.items()}
    extended_design = {route: decision.projections(array, gates) for route, array in extended.items()}
    for route, (actions, likelihoods) in extended_action.items():
        assert actions == old_action[route][0]
        decision.validate(extended_prior, likelihoods, extended_design[route])
    tape = []
    for group, panel in enumerate(experiment.PANELS):
        scope = experiment.scope(group, namespace)
        fixed_order = {}
        for route in (0, 1):
            seed = Random(f"{namespace}/fixed/{scope}/{route}")
            fixed_order[route] = [(gate, tuple(sorted(seed.sample(range(4), 2))))
                                  for gate in seed.sample(gates, experiment.PROBES // 2)]
        for strategy in strategies:
            seen_gates = {0: set(), 1: set()}
            observed = {0: [], 1: []}
            for slot in range(0, experiment.PROBES, 2):
                for route in (0, 1):
                    actions, legacy_likelihood = old_action[route]
                    eligible = [index for index, (gate, _) in enumerate(actions)
                                if strategy == BASELINE or gate not in seen_gates[route]]
                    if strategy == FIXED:
                        chosen = actions.index(fixed_order[route][slot // 2])
                        score, tie = None, None
                    elif strategy == TARGET:
                        prior = support.posterior(extended, extended_prior, observed)
                        _, joint = extended_action[route]
                        gain = support_information(prior, joint)
                        brier = decision.risk_gain(prior, joint, extended_design[route])
                        chosen = max(eligible, key=lambda i: (round(float(gain[i]), 12), round(float(brier[i]), 12), -i))
                        score, tie = float(gain[chosen]), float(brier[chosen])
                    else:
                        prior = support.posterior(old, legacy_prior, {route: observed[route]})
                        gain = decision.risk_gain(prior, legacy_likelihood, old_design[route])
                        chosen = max(eligible, key=lambda i: (round(float(gain[i]), 12), -i))
                        score, tie = float(gain[chosen]), None
                    assert chosen in eligible
                    gate, points = actions[chosen]
                    seen_gates[route].add(gate)
                    pair = []
                    known = seen = 0
                    for offset, point in enumerate(points):
                        episode = (group * 2 + route) * experiment.PROBES + slot + offset
                        read = partial(capture, calls, episode, path=route, gate=gate, strategy=strategy)
                        approval = read("approvalContext", point, 10)
                        parser = read("preview", point, 20)
                        assert approval["gate"] == gate and parser["values"]["preview-dispatch"] == route
                        known |= 1 << point
                        seen |= parser["values"]["parser"] << point
                        pair.append({"episode": episode, "approval": approval, "parser": parser})
                    observed[route].append((gate, known, seen))
                    tape.append({"scope": scope, "panel": panel, "branch": route, "strategy": strategy,
                                 "selectionScore": score, "tieBreakBrierGain": tie, "interventions": pair})
    return tape


def physical_run(calls, source, release, run=RUN):
    namespace = NAMESPACES[run]
    capture = partial(experiment.capture, namespace=namespace)
    prefix = partial(local.prefix, case_world=partial(experiment.world, namespace=namespace),
                     capture_case=capture, role_for=experiment.transport)
    outcome = partial(local.outcome, capture_case=capture)
    models = experiment.calibration_source(source)
    tape = collect(calls, models, namespace, capture)
    archive = {"run": run, "release": release, "namespace": namespace,
               "sourceSha256": sha256(source.read_bytes()).hexdigest(), "calibrationSeal": grouped.seal(tape), "calibration": tape}
    states = support.verified_calibration(archive, namespace, STRATEGIES)
    fitted, novel_mass = support.fit(states, models)
    forecasts = {strategy: [] for strategy in STRATEGIES}
    rows = []
    for episode in range(experiment.CALIBRATION_CASES, experiment.END):
        row = prefix(calls, episode)
        scope = row["effective"]["request"]["scope_id"]
        for strategy in STRATEGIES:
            forecasts[strategy].append(support.forecast(row, row["preview"], fitted[strategy][scope]))
        rows.append(row)
    seal = grouped.seal({"evidence": rows, "forecasts": forecasts})
    for row in rows:
        row["actual"] = outcome(calls, row)
        episode = row["episode"]
        if episode % 8 == (episode // 8) % 8:
            request = row["preview"]["request"]
            row["correction"] = capture(calls, episode, "preview", request["profile"], 80, path=request["path"])
    assert grouped.seal({"evidence": [{k: v for k, v in row.items() if k not in ("actual", "correction")} for row in rows],
                         "forecasts": forecasts}) == seal
    archive.update(rows=rows, forecasts=forecasts, forecastSeal=seal, novelSupportMass=novel_mass)
    truth, corrections = support.confirm_outcomes(archive, namespace, forecasts, fitted)
    assert corrections == 64 and len(rows) == 512
    archive["summary"] = score(archive, states, truth)
    archive["physicalCalls"] = 4 * len(tape) + 7 * len(rows) + corrections
    assert archive["physicalCalls"] == 4672
    return archive


def score(archive, states, truth):
    forecasts, rows = archive["forecasts"], archive["rows"]
    per_strategy = support.summarize(rows, forecasts, truth)
    draws = support.block_draws(rows)
    novel = np.array([row["panel"].startswith("novel/") for row in rows])
    learned_loss = {strategy: (np.array([p["learnedSupport"] for p in values]) - truth)**2
                    for strategy, values in forecasts.items()}
    baseline = learned_loss[BASELINE]
    initiative = {}
    for strategy in STRATEGIES:
        delta = baseline - learned_loss[strategy]
        gate_counts = [len({gate for gate, _, _ in lane}) for scope in states[strategy].values() for lane in scope]
        if strategy != BASELINE:
            assert set(gate_counts) == {4}
        initiative[strategy] = {"overallGain": float(delta.mean()), "novelGain": float(delta[novel].mean()),
                               "interval": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
                               "distinctApprovalStates": dict(sorted((i, gate_counts.count(i)) for i in set(gate_counts)))}
    evidence_gate = initiative[DIVERSE]["interval"][0] > 0 and initiative[DIVERSE]["novelGain"] > 0
    diverse = per_strategy[DIVERSE]["pairedGains"]
    baselines_gate = all(diverse[model]["overall"] > 0 for model in ("directSupport", "resetDirect", "uniform")) and (
        learned_loss[DIVERSE].mean() < learned_loss[FIXED].mean())
    novel_gate = all(diverse[model]["novel"] >= 0 for model in ("directSupport", "uniform"))
    return {"policyImprovement": initiative, "sameEvidence": per_strategy,
            "gates": {"selectionEvidence": evidence_gate, "directAndUniform": bool(baselines_gate), "novel": novel_gate}}


def replay(archive, source):
    transcript = {role: {} for role in stage.TRANSPORTS}

    def register(entry, role=None):
        request = entry["request"]
        collector = transcript[role or experiment.transport(request["episode"])]
        key = tuple(sorted(request.items()))
        assert key not in collector
        collector[key] = entry["packet"]

    for trial in archive["calibration"]:
        for item in trial["interventions"]:
            register(item["approval"])
            register(item["parser"])
    for row in archive["rows"]:
        for entry in (*row["initial"], row["effective"], row["preview"], row["actual"]):
            register(entry, row["transport"])
        if "correction" in row:
            register(row["correction"], row["transport"])
    calls = {role: (lambda request, role=role: transcript[role].pop(tuple(sorted(request.items())))) for role in transcript}
    result = json.loads(json.dumps(physical_run(calls, source, archive["release"], archive["run"]), sort_keys=True))
    assert result == archive and not any(transcript.values())
    return {"rows": len(result["rows"]), "physicalCalls": result["physicalCalls"], "seal": result["forecastSeal"]}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--evaluate", action="store_true")
    modes.add_argument("--audit", type=Path)
    modes.add_argument("--stdio", action="store_true")
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = REPLICATION_RUN if args.replicate else RUN
    namespace = NAMESPACES[run]
    if args.stdio:
        grouped.stdio(partial(experiment.provider, "mcp", namespace=namespace), name="Coverage-controlled parser witness",
                      structured=True, payload_model=experiment.Request)
        return
    if args.audit:
        print(json.dumps(replay(stage.load_archive(args.audit), args.source), sort_keys=True))
        return
    with (persistent_http_tool(publication=experiment.API, provider=partial(experiment.provider, "openapi", namespace=namespace),
                               endpoint=routes.ROUTE) as http,
          grouped.mcp_tool(__file__, arguments=("--replicate",) if args.replicate else (), structured=True) as mcp):
        result = physical_run({"openapi": http, "mcp": mcp}, args.source, args.release, run)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
        handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
