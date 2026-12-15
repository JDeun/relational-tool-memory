"""Separate diagnostic information from model error on the verified R614 tape."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import rtm_approval_coverage as coverage
import rtm_grouped_memory_training as grouped
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
from rtm_approval_support_audit import posterior, prediction, verified_parser

RUN = 615


def pooled_states(tape):
    merged = defaultdict(dict)
    readings = Counter()
    for trial in tape:
        for item in trial["interventions"]:
            parser = item["parser"]
            request = parser["request"]
            scope, gate, route = (request[key] for key in ("scope_id", "gate", "path"))
            key = request["policy_instance"], route, gate
            point = 1 << request["profile"]
            flag = parser["values"]["parser"] * point
            known, outcome = merged[scope].get(key, (0, 0))
            assert not known & point or outcome & point == flag
            merged[scope][key] = known | point, outcome | flag
            readings[scope] += 1
    states = {scope: [(gate, route, known, outcome) for (_, route, gate), (known, outcome) in sorted(records.items())]
              for scope, records in merged.items()}
    counts = {scope: {"recordedProfiles": readings[scope], "distinctProfiles": sum(known.bit_count() for _, _, known, _ in rows),
                      "distinctPolicyApprovalStates": len(rows)} for scope, rows in states.items()}
    return states, counts


def verified_rows(archive):
    forecasts, rows = archive["forecasts"], archive["rows"]
    assert grouped.seal({"evidence": [{k: v for k, v in row.items() if k not in ("actual", "correction")} for row in rows],
                         "forecasts": forecasts}) == archive["forecastSeal"]
    for row in rows:
        role, query = row["transport"], row["query"]
        actual, witness, preview = (row[key] for key in ("actual", "effective", "preview"))
        request = witness["request"]
        scope = request["scope_id"]
        for entry in (*row["initial"], witness, preview, actual):
            assert verified_parser(entry, role, coverage.NAMESPACE)["request"]["scope_id"] == scope
            assert entry["request"]["episode"] == row["episode"]
        route = witness["values"]["dispatch"]
        assert route == preview["values"]["preview-dispatch"] == actual["values"]["dispatch"]
        assert actual["request"]["phase"] == "outcome" and actual["request"]["profile"] == query
        gate, known, seen = local.observed_state(row, preview)
        assert not known & (1 << query)
        yield row["panel"], scope, (gate, route, known, seen, query), actual["values"]["parser"]


def metrics(scored):
    conditional, regret, realized = Fraction(), Fraction(), Fraction()
    for estimate, target, label in scored:
        conditional += target * (1 - target)
        regret += (estimate - target)**2
        actual = (estimate - label)**2
        realized += actual
        direct = target * (1 - estimate)**2 + (1 - target) * estimate**2
        assert direct == target * (1 - target) + (estimate - target)**2
    n = len(scored)
    return {"rows": n, "generatorBrier": float(conditional / n), "excessBrier": float(regret / n),
            "expectedBrier": float((conditional + regret) / n), "observedBrier": float(realized / n)}


def audit(archive):
    assert archive["run"] == coverage.RUN and archive["namespace"] == coverage.NAMESPACE
    calibrated = support.verified_calibration(archive, coverage.NAMESPACE, coverage.STRATEGIES)
    cohorts = {planner: {scope: [(gate, route, mask, value) for route, lane in enumerate(runs)
                                 for gate, mask, value in lane] for scope, runs in scopes.items()}
               for planner, scopes in calibrated.items()}
    cohorts["deduplicatedPooled"], pooled_counts = pooled_states(archive["calibration"])
    rows = list(verified_rows(archive))
    panel_by_scope = {scope: panel for panel, scope, _, _ in rows}
    assert len(rows) == 512 and len(panel_by_scope) == 8
    results = {}
    for planner, scopes in cohorts.items():
        beliefs, known_support = {}, {}
        for scope, states in scopes.items():
            beliefs[scope] = posterior(states, split_pairs=False)
            valid = tuple(panel for panel in coverage.experiment.PANELS
                          if panel.split("/")[0] == panel_by_scope[scope].split("/")[0])
            known_support[scope] = posterior(states, split_pairs=False, panels=valid)
        predictions = defaultdict(list)
        for index, (panel, scope, inputs, label) in enumerate(rows):
            truth = prediction({panel: Fraction(1)}, *inputs)
            estimates = {"equalPrior": prediction(beliefs[scope], *inputs),
                         "knownSupport": prediction(known_support[scope], *inputs)}
            if planner in archive["forecasts"]:
                values = archive["forecasts"][planner][index]
                estimates.update({key: Fraction(str(round(values[key], 12))) for key in ("learnedSupport", "directSupport")})
            for method, estimate in estimates.items():
                predictions[method].append((estimate, truth, label))
        results[planner] = {"observedPolicyApprovalStates": sum(map(len, scopes.values())),
                            "correctSupportMass": {panel_by_scope[scope]: float(sum(mass for panel, mass in weights.items()
                                                   if panel.split("/")[0] == panel_by_scope[scope].split("/")[0]))
                                                   for scope, weights in beliefs.items()},
                            "methods": {method: {"all": metrics(cases), "novel": metrics([case for case, row in
                                                                                         zip(cases, rows, strict=True)
                                                                                         if row[0].startswith("novel/")])}
                                        for method, cases in predictions.items()}}
    return {"run": RUN, "physicalRun": coverage.RUN, "release": archive["release"],
            "evidenceRoundingDigits": 12, "pooledCounts": pooled_counts, "summary": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(stage.load_archive(args.archive)), sort_keys=True, indent=2))
