"""Infer candidate structure support from a frozen reader and signed probe pairs."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_grouped_memory_training as grouped
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision
import rtm_staged_relation_prior as memory
from rtm_approval_support_audit import verified_parser

PLANNERS = ("learnedRiskPair", "directRiskPair")
SOURCE_MODELS = {"learned": "forecastTrained", "direct": "versionedDirect"}
COMPARATORS = ("directSupport", "learnedExisting", "directExisting", "learnedLegacy", "directLegacy", "uniform")
UNIFORM = np.full((16, 16), 1 / 16)
MASKS = np.arange(16)


def family_density(parents):
    families = np.array([[local.family(gate, mask) for mask in MASKS] for gate in MASKS[1:]])
    average = np.mean(tuple(parents.values()), axis=0)
    counts = np.bincount(families.ravel())
    mass = np.bincount(families.ravel(), weights=average[1:].ravel(), minlength=len(counts))
    ratios = np.divide(16 * mass, counts, out=np.zeros_like(mass), where=counts != 0)
    return np.vstack((np.ones(16), ratios[families]))


def normalize(values):
    return values / values.sum(axis=-1, keepdims=True)


def support_models(parents):
    density = family_density(parents)
    complement = 1 / (density + .25)
    conditional = {}
    for route, parent in parents.items():
        novel = normalize(parent**.5 * complement)
        existing_models = revision.transform_models(parent)[:-1]
        novel_models = revision.transform_models(novel)[:-1]
        conditional[route] = np.concatenate((existing_models, normalize(density)[None],
                                             novel_models, normalize(complement)[None], UNIFORM[None]))
    family_prior = experiment.prior_weights()
    prior = np.concatenate((.4375 * family_prior, .4375 * family_prior, [.125]))
    assert np.isclose(prior.sum(), 1.)
    assert all(np.allclose(array.sum(axis=-1), 1.) for array in conditional.values())
    return conditional, prior


def verified_calibration(archive, namespace, planners=PLANNERS):
    trials = archive["calibration"]
    assert grouped.seal(trials) == archive["calibrationSeal"]
    observed = {planner: defaultdict(lambda: ([], [])) for planner in planners}
    for trial in trials:
        planner = trial["strategy"]
        if planner not in observed:
            continue
        scope, route = trial["scope"], trial["branch"]
        gate = instance = None
        known = seen = 0
        pair = trial["interventions"]
        assert len(pair) == 2
        for item in pair:
            role = experiment.transport(item["episode"])
            proof = item["approval"]
            check = verified_parser(item["parser"], role, namespace)
            request = check["request"]
            approved = experiment.observe_approval(role, proof["request"], proof["packet"], f"{role}-{scope}", namespace)
            assert approved == proof
            binding = ("episode", "profile", "scope_id", "gate", "policy_instance", "path", "strategy")
            assert all(request[key] == proof["request"][key] for key in binding)
            assert request["episode"] == item["episode"] and request["scope_id"] == scope and request["strategy"] == planner
            assert request["phase"] == "preview" and proof["request"]["phase"] == "approvalContext"
            assert request["path"] == check["values"]["preview-dispatch"] == route
            assert proof["gate"] == request["gate"]
            if instance is None:
                gate, instance = proof["gate"], request["policy_instance"]
            assert gate == proof["gate"] and instance == request["policy_instance"]
            assert instance is not None and instance == experiment.policy_instance(item["episode"], planner)
            point = 1 << request["profile"]
            assert not known & point
            known |= point
            seen |= point * check["values"]["parser"]
        observed[planner][scope][route].append((gate, known, seen))
    assert all(len(scopes) == 8 for scopes in observed.values())
    assert all(len(route) == 4 for scopes in observed.values() for routes in scopes.values() for route in routes)
    return observed


def posterior(models, prior, observations, *, split_pairs=False):
    logs = np.log(prior)
    for route, route_observations in observations.items():
        for gate, known, seen in route_observations:
            parts = [1 << point for point in range(4) if known & (1 << point)] if split_pairs else [known]
            for part in parts:
                match = (MASKS & part) == (seen & part)
                logs += np.log(models[route][:, gate, match].sum(axis=-1))
    return normalize(np.exp(logs - logs.max()))


def fit(observations, source):
    prepared = {}
    for name, label in SOURCE_MODELS.items():
        parents = {route: values[label] for route, values in source.items()}
        candidates, prior = support_models(parents)
        legacy = {route: revision.transform_models(parent) for route, parent in parents.items()}
        prepared[name] = candidates, prior, legacy
    fitted, support = {}, {}
    for planner, scopes in observations.items():
        fitted[planner], support[planner] = {}, {}
        for scope, route_states in scopes.items():
            scoped = dict(enumerate(route_states))
            state = [{"uniform": UNIFORM, "resetDirect": local.direct(rows)} for rows in route_states]
            support[planner][scope] = {}
            for name, (candidates, prior, legacy) in prepared.items():
                family = len(experiment.prior_weights())
                retained = np.r_[np.arange(family), 2 * family]
                shared = posterior(candidates, prior, scoped)
                independent_pair = posterior(candidates, prior, scoped, split_pairs=True)
                existing = {route: array[retained] for route, array in candidates.items()}
                existing_only = posterior(existing, normalize(prior[retained]), scoped)
                support[planner][scope][name] = float(shared[family:2 * family].sum())
                for route, distribution in enumerate(state):
                    single_route = {route: route_states[route]}
                    route_local = posterior(candidates, prior, single_route)
                    old = posterior(legacy, experiment.prior_weights(), single_route)
                    updates = {"Support": (shared, candidates), "RouteLocal": (route_local, candidates),
                               "SplitPairs": (independent_pair, candidates), "Existing": (existing_only, existing),
                               "Legacy": (old, legacy)}
                    for label, (weights, models) in updates.items():
                        distribution[name + label] = np.einsum("h,hgm->gm", weights, models[route])
            fitted[planner][scope] = state
    return fitted, support


def forecast(row, preview, distributions):
    current = row["effective"]
    route = current["values"]["dispatch"]
    assert route == preview["values"]["preview-dispatch"]
    state = local.observed_state(row, preview)
    assert not state[1] & (1 << row["query"])
    return {name: memory.probability(array, state, row["query"]) for name, array in distributions[route].items()}


def predict(archive, namespace, fitted):
    forecasts = {planner: [] for planner in PLANNERS}
    for row in archive["rows"]:
        role, query, preview = (row[key] for key in ("transport", "query", "preview"))
        for entry in (*row["initial"], row["effective"], preview):
            verified_parser(entry, role, namespace)
        current = row["effective"]["request"]
        scope = current["scope_id"]
        assert current["profile"] == query and current["phase"] == "current"
        assert all(item["request"]["episode"] == row["episode"] and item["request"]["scope_id"] == scope
                   for item in (*row["initial"], preview, row["effective"]))
        assert role == experiment.transport(row["episode"]) and preview["request"]["phase"] == "preview"
        assert row["planSeal"] == grouped.seal({"initial": row["initial"], "effective": row["effective"],
                                               "point": preview["request"]["profile"]})
        for planner in PLANNERS:
            p = forecast(row, preview, fitted[planner][scope])
            old_name = "learnedLegacy" if planner.startswith("learned") else "directLegacy"
            assert abs(p[old_name] - row["p"][planner]) < 1e-12
            forecasts[planner].append(p)
    return forecasts


def confirm_outcomes(archive, namespace, forecasts, fitted):
    truth = []
    corrections = 0
    for i, row in enumerate(archive["rows"]):
        role = row["transport"]
        actual = verified_parser(row["actual"], role, namespace)
        req, current = actual["request"], row["effective"]
        assert req["phase"] == "outcome" and req["episode"] == row["episode"] and req["profile"] == row["query"]
        assert req["scope_id"] == current["request"]["scope_id"] and actual["values"]["dispatch"] == current["values"]["dispatch"]
        truth.append(actual["values"]["parser"])
        if "correction" not in row:
            continue
        changed = verified_parser(row["correction"], role, namespace)
        old = row["preview"]
        assert changed["request"] == (old["request"] | {"sequence": 80}) and changed["values"] == old["values"]
        for planner in forecasts:
            assert forecast(row, changed, fitted[planner][req["scope_id"]]) == forecasts[planner][i]
        corrections += 1
    return np.asarray(truth), corrections


def block_draws(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["effective"]["request"]["scope_id"], row["tool"]].append(index)
    blocks = np.asarray(list(groups.values())).reshape(len(groups), -1, 8)
    assert blocks.shape == (32, 2, 8)
    rng = np.random.default_rng(612613)
    draw = rng.integers(0, 2, size=(8192, len(blocks), 2))
    return blocks[np.arange(len(blocks))[None, :, None], draw].reshape(len(draw), -1)


def summarize(rows, forecasts, truth, challenger="learnedSupport"):
    draws = block_draws(rows)
    novel = np.asarray([row["panel"].startswith("novel/") for row in rows])
    scopes = np.asarray([row["panel"] for row in rows])
    result = {}
    for planner, readouts in forecasts.items():
        arms = tuple(readouts[0])
        losses = {arm: (np.asarray([readout[arm] for readout in readouts]) - truth)**2 for arm in arms}
        base = losses[challenger]
        gains = {}
        for arm in arms:
            if arm == challenger:
                continue
            delta = losses[arm] - base
            gains[arm] = {"overall": float(delta.mean()), "novel": float(delta[novel].mean()),
                          "interval": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
        result[planner] = {"brier": {arm: float(loss.mean()) for arm, loss in losses.items()},
                           "panelBrier": {panel: {arm: float(loss[scopes == panel].mean()) for arm, loss in losses.items()}
                                          for panel in experiment.PANELS}, "pairedGains": gains}
    return result


def evaluate(archive, source):
    old = archive["run"] == experiment.DECISION_RUN
    assert old or archive["run"] == experiment.REPLICATION_RUN
    namespace = experiment.DECISION_NAMESPACE if old else experiment.REPLICATION_NAMESPACE
    assert old or archive["namespace"] == namespace
    assert sha256(source.read_bytes()).hexdigest() == archive["sourceSha256"]
    calibrated = verified_calibration(archive, namespace)
    fitted, support = fit(calibrated, experiment.calibration_source(source))
    predictions = predict(archive, namespace, fitted)
    seals = {planner: grouped.seal(readouts) for planner, readouts in predictions.items()}
    truth, corrections = confirm_outcomes(archive, namespace, predictions, fitted)
    assert len(truth) == 512 and corrections == 64
    summary = summarize(archive["rows"], predictions, truth)
    main = summary[PLANNERS[0]]["pairedGains"]
    secondary = summary[PLANNERS[1]]["pairedGains"]
    primary_gate = all(main[arm]["interval"][0] > 0 for arm in COMPARATORS)
    novel_gate = all(main[arm]["novel"] >= 0 for arm in ("directSupport", "uniform"))
    alternate_gate = all(secondary[arm]["overall"] >= 0 for arm in ("directSupport", "uniform"))
    return {"run": 612 if old else 613, "physicalRun": archive["run"], "release": archive["release"],
            "cases": len(truth), "corrections": corrections, "pairedObservations": 128,
            "forecastSeals": seals, "sourceSha256": archive["sourceSha256"], "novelSupportMass": support,
            "physicalForecastSeal": archive["forecastSeal"], "physicalCalibrationSeal": archive["calibrationSeal"],
            "gates": {"primary": primary_gate, "novel": novel_gate, "alternate": alternate_gate}, "summary": summary,
            "predictions": predictions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(stage.load_archive(args.archive), args.source), sort_keys=True, separators=(",", ":")))
