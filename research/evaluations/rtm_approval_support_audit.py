"""Exact reference inference on the signed physical tapes from R607 and R608."""

import argparse
import json
from fractions import Fraction
from functools import cache
from pathlib import Path

import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
from rtm_route_revision_identifiability import mass

RUN = 611


@cache
def projected(gate, route, novel, change, known, seen, query=None):
    distribution = mass(gate, route, novel, change)
    return sum((probability for mask, probability in enumerate(distribution) if mask & known == seen
                and (query is None or mask & (1 << query))), Fraction())


def parameters(panel):
    support, change = panel.split("/")
    return support == "novel", change


def verified_parser(record, role, namespace):
    request = record["request"]
    recovered = routes.observe(role, request, record["packet"], namespace=namespace, policy_version=experiment.VERSION,
                               evidence_scope=f"{role}-{request['scope_id']}")
    assert recovered == record
    return recovered


def calibrated_states(archive, namespace):
    data = {}
    pair_count = 0
    for trial in archive["calibration"]:
        seen = known = 0
        scope, branch, strategy = (trial[key] for key in ("scope", "branch", "strategy"))
        items = trial.get("interventions", [trial])
        pair_count += int(len(items) == 2)
        gates = set()
        instances = set()
        for item in items:
            role = experiment.transport(item["episode"])
            proof = item["approval"]
            verified = experiment.observe_approval(role, proof["request"], proof["packet"], f"{role}-{scope}", namespace)
            assert verified == proof
            check = verified_parser(item["parser"], role, namespace)
            assert check["values"]["preview-dispatch"] == branch
            assert proof["request"]["scope_id"] == check["request"]["scope_id"] == scope
            assert proof["request"]["strategy"] == check["request"]["strategy"] == strategy
            assert proof["gate"] == check["request"]["gate"]
            point = check["request"]["profile"]
            assert not known & (1 << point)
            known |= 1 << point
            seen |= check["values"]["parser"] << point
            gates.add(proof["gate"])
            if len(items) == 2:
                assert proof["request"]["policy_instance"] == check["request"]["policy_instance"]
                instances.add(check["request"]["policy_instance"])
        assert len(gates) == 1 and (len(items) == 1 or len(instances) == 1)
        gate, = gates
        data.setdefault((trial["panel"], strategy), []).append((gate, branch, known, seen))
    return data, pair_count


def posterior(observations, split_pairs, panels=experiment.PANELS):
    likelihoods = {panel: Fraction(1, len(panels)) for panel in panels}
    for gate, route, known, seen in observations:
        bits = (tuple(1 << point for point in range(4) if known & (1 << point)) if split_pairs else (known,))
        for panel in likelihoods:
            for part in bits:
                likelihoods[panel] *= projected(gate, route, *parameters(panel), part, seen & part)
    total = sum(likelihoods.values())
    assert total > 0
    return {panel: probability / total for panel, probability in likelihoods.items()}


def prediction(hypotheses, gate, route, known, seen, query):
    total = yes = Fraction()
    for panel, prior in hypotheses.items():
        novel, change = parameters(panel)
        total += prior * projected(gate, route, novel, change, known, seen)
        yes += prior * projected(gate, route, novel, change, known, seen, query)
    return yes / total if total else Fraction(1, 2)


def audit(archive):
    run = archive["run"]
    assert run in (experiment.RUN, experiment.DECISION_RUN)
    namespace = experiment.NAMESPACE if run == experiment.RUN else experiment.DECISION_NAMESPACE
    states, pair_count = calibrated_states(archive, namespace)
    result = {}
    for (panel, arm), observations in states.items():
        measurements = result.setdefault(panel, {})
        estimates = {"asExecuted": posterior(observations, False), "splitPairs": posterior(observations, True)}
        selected = [row for row in archive["rows"] if row["panel"] == panel]
        scores = {}
        for label, estimate in estimates.items():
            brier = expected = exact = Fraction()
            for row in selected:
                branch = row["effective"]["values"]["dispatch"]
                gate, known, seen = local.observed_state(row, row["preview"])
                query = row["query"]
                probability = prediction(estimate, gate, branch, known, seen, query)
                truth = prediction({panel: Fraction(1)}, gate, branch, known, seen, query)
                exact += truth * (1 - truth)
                expected += truth * (1 - truth) + (probability - truth)**2
                brier += (row["actual"]["values"]["parser"] - probability)**2
            novel, _ = parameters(panel)
            scores[label] = {"topologySupportMass": float(sum(q for candidate, q in estimate.items() if parameters(candidate)[0] == novel)),
                             "trueChangeAndSupportMass": float(estimate[panel]),
                             "generatorBrier": float(exact / len(selected)), "expectedBrier": float(expected / len(selected)),
                             "observedBrier": float(brier / len(selected))}
        measurements[arm] = scores
    return {"pairedObservations": pair_count, "scopes": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, action="append", required=True)
    args = parser.parse_args()
    data = [stage.load_archive(path) for path in args.archive]
    print(json.dumps({"run": RUN, "diagnostics": {archive["run"]: audit(archive) for archive in data}}, indent=2, sort_keys=True))
