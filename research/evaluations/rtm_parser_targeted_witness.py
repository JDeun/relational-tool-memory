"""Compare same-budget parser witness selection and exact conditional risk."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean

import rtm_approval_coverage as coverage
import rtm_approval_support_audit as exact
import rtm_effective_route_memory as routes
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_parser_memory_holdout as holdout
import rtm_parser_query_supervision as selection
import rtm_parser_topology_expert as topology
import rtm_query_memory_regret as regret
import rtm_query_memory_retest as retest
import torch
from rtm_staged_relation_prior import CELLS

RUN = 661
LEARNED = topology.EXPERT
DIRECT = topology.DIRECT
STRUCTURE = "inferredDirect"
FIXED = "fixed"
READOUTS = (LEARNED, DIRECT)
PLANNERS = (LEARNED, DIRECT, STRUCTURE, FIXED)
MODEL_NAMES = (LEARNED, DIRECT, STRUCTURE)


def approved_menu(states, target):
    return [(route, point) for route, (gate, known, _) in enumerate(states) for point in range(4)
            if point != target and gate & (1 << point) and not known & (1 << point)]


def observe(states, action, result):
    route, point = action
    gate, known, seen = states[route]
    bit = 1 << point
    assert gate & bit and not known & bit
    updated = list(states)
    updated[route] = gate, known | bit, seen | (result << point)
    return updated


def numeric_mass(models, weights, states, branch, target):
    gate, known, seen = states[branch]
    other_gate, other_known, other_seen = states[1 - branch]
    own = models[branch][:, gate] * ((support.MASKS & known) == seen)
    other = models[1 - branch][:, other_gate, (support.MASKS & other_known) == other_seen].sum(-1)
    marginal = (weights * other) @ own
    return float(marginal.sum()), float(marginal @ CELLS[:, target])


def candidate_predictions(models, weights, states, branch, target, menu):
    total, yes = numeric_mass(models, weights, states, branch, target)
    assert total > 0
    base = yes / total
    alternatives = {}
    for action in menu:
        distributions = [numeric_mass(models, weights, observe(states, action, result), branch, target)
                         for result in (0, 1)]
        assert abs(sum(mass for mass, _ in distributions) - total) <= 1e-12
        assert abs(sum(mass for _, mass in distributions) - yes) <= 1e-12
        forecast = [(mass / total, success / mass) for mass, success in distributions]
        risk = sum(prob * pred * (1 - pred) for prob, pred in forecast)
        assert risk <= base * (1 - base) + 1e-12
        alternatives[action] = risk, [pred for _, pred in forecast]
    return base, alternatives


def exact_after(panel, states, branch, target, action):
    route, point = action
    gate, known, seen = states[route]
    novel, change = exact.parameters(panel)
    total = exact.projected(gate, route, novel, change, known, seen)
    yes = exact.projected(gate, route, novel, change, known, seen, point)
    assert total > 0
    result_mass = (1 - yes / total, yes / total)
    truth = {panel: Fraction(1)}
    return tuple((float(prob), float(regret.exact_prediction(truth, observe(states, action, result), branch, target, both=True)))
                 if prob else (0., 0.) for result, prob in enumerate(result_mass))


def score_case(row, reference, offered, posterior):
    branch = row["effective"]["values"]["dispatch"]
    scope = row["effective"]["request"]["scope_id"]
    target = row["query"]
    states, _ = routes.states(row["initial"], (row["preview"],), include_pool=False)
    menu = approved_menu(states, target)
    predictions = {arm: candidate_predictions(offered[arm], posterior[scope][arm], states, branch, target, menu)
                   for arm in MODEL_NAMES}
    truth, selected, scored = reference["truth"], {}, {}
    for arm, (base, _) in predictions.items():
        assert abs(base - reference["forecasts"][arm]) < 1e-12
    if menu:
        selected = {arm: min(menu, key=lambda action: (round(predictions[arm][1][action][0], 12), action))
                    for arm in MODEL_NAMES}
        selected[FIXED] = menu[0]
    outcomes = {action: exact_after(row["panel"], states, branch, target, action) for action in menu}
    assert all(abs(sum(mass * probability for mass, probability in values) - truth) <= 1e-12
               for values in outcomes.values())
    floor = truth * (1 - truth)
    oracle = min((sum(mass * prob * (1 - prob) for mass, prob in values) for values in outcomes.values()), default=floor)
    for arm in READOUTS:
        base, options = predictions[arm]
        start = floor + (base - truth)**2
        losses = {}
        for action, values in outcomes.items():
            losses[action] = sum(mass * (prob * (1 - prob) + (estimate - prob)**2)
                                 for (mass, prob), estimate in zip(values, options[action][1], strict=True))
        scored[arm] = {name: losses[selected[name]] if menu else start for name in PLANNERS}
        scored[arm].update(noExtraCall=start, oracleActionSameReadout=min(losses.values(), default=start))
    return {"panel": row["panel"], "menu": len(menu), "targetBranch": branch, "actions": selected, "risk": scored,
            "trueLawFloor": floor, "trueLawOracleActionFloor": oracle}


def summarize(rows):
    summaries = {}
    for cohort in ("all", "familiar", "novel"):
        current = [row for row in rows if cohort == "all" or row["panel"].startswith(cohort + "/")]
        choices = [row for row in current if row["actions"]]
        expected = {arm: {planner: mean(row["risk"][arm][planner] for row in current)
                          for planner in current[0]["risk"][arm]} for arm in READOUTS}
        gains = {arm: {planner: expected[arm][planner] - expected[arm][LEARNED] for planner in (DIRECT, STRUCTURE, FIXED)}
                 for arm in READOUTS}
        summaries[cohort] = {"cases": len(current), "oneExtraCall": len(choices), "expectedBrier": expected,
                             "gainWithLearnedSelection": gains,
                             "differentActionsFromLearned": {arm: sum(row["actions"][arm] != row["actions"][LEARNED]
                                                                        for row in choices)
                                                             for arm in PLANNERS if arm != LEARNED},
                             "extraCallsOnOtherRoute": {arm: sum(row["actions"][arm][0] != row["targetBranch"]
                                                                  for row in choices) for arm in PLANNERS},
                             "casesByMenuSize": dict(Counter(row["menu"] for row in current)),
                             "trueLawBrier": mean(row["trueLawFloor"] for row in current),
                             "trueLawBrierAfterOracleAction": mean(row["trueLawOracleActionFloor"] for row in current)}
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = coverage.experiment.calibration_source(args.source)
    offered, prior, _ = selection.models(stage.load_archive(args.history), source)
    candidate, seal = retest.model_choice(args)
    offered[LEARNED] = topology.expert_model(offered, candidate, prior)
    records, hashes = defaultdict(list), {}
    splits = set()
    for path in args.tape:
        tape = stage.load_archive(path)
        run = tape["run"]
        if run == retest.RUN:
            assert tape["selectionSha256"] == seal and tape["split"] not in splits
            splits.add(tape["split"])
        else:
            assert run == coverage.REPLICATION_RUN and run not in records
        reference = topology.capture_rows(tape, offered, prior, candidate)
        calibration = support.verified_calibration(tape, tape["namespace"], (holdout.PLANNER,))[holdout.PLANNER]
        posterior = {scope: {arm: support.posterior(offered[arm], prior, dict(enumerate(witness))) for arm in MODEL_NAMES}
                     for scope, witness in calibration.items()}
        records[run].extend(score_case(row, score, offered, posterior) for row, score in zip(tape["rows"], reference, strict=True))
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    assert splits == set(retest.SPLITS) and set(records) == {coverage.REPLICATION_RUN, retest.RUN}
    assert [len(records[run]) for run in (coverage.REPLICATION_RUN, retest.RUN)] == [512, 1024]
    reports = {run: summarize(rows) for run, rows in records.items()}
    gates = {arm: {planner: all(report["novel"]["gainWithLearnedSelection"][arm][planner] >= 0 for report in reports.values())
                   and mean(report["all"]["gainWithLearnedSelection"][arm][planner] for report in reports.values()) >= .001
                   for planner in (DIRECT, FIXED)} for arm in READOUTS}
    print(json.dumps({"run": RUN, "previousSelectionSha256": seal, "additionalPhysicalCalls": 0,
                      "gates": gates, "proceedToFreshTrial": all(all(results.values()) for results in gates.values()),
                      "tapes": reports, "archives": hashes}, sort_keys=True, indent=2))
