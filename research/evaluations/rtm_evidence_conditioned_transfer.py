"""Compare two-prior plans and an evidence-conditioned neural residual."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_competing_relation_probes import competing_states
from rtm_composed_measurement_relations import (
    EXPANDED,
    EXPANDED_PRIORS,
    GUARD_PRIORS,
    binding_channel,
    extrapolate,
    neural_forecasts,
)
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_learned_competing_readout import FROZEN
from rtm_learned_source_acquisition import HistoricalPolicies, seal
from rtm_measured_relation_conditions import (
    initial_reads,
    install,
    resolve,
    witnessed_target,
)
from rtm_measured_relation_followup import METERS, Planning, perform
from rtm_partial_source_transfer import ARCHITECTURES, partial_world
from rtm_source_reading_plan import confidence_interval, source_candidates
from rtm_sparse_policy_transfer import CELLS, DEVELOPMENT, restore_training
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS, execute

START = 70000
CONTROLS = ("low", "mid", "high", "frozen_meter")
EVIDENCE_CLASSES = ("0", "1", "unread")


def is_alternate(number):
    return number // 2 % 2 == 1


def provider(database, world, kind, profile, malformed, marker):
    return resolve(database, world, kind, profile, malformed, marker, alternate=is_alternate(world))


def midpoint(first, second):
    return [(p + q) * .5 for p, q in zip(first, second, strict=True)]


def brier_risk(predictions, probabilities):
    return mean(q * (1 - q) + (p - q) ** 2 for p, q in zip(predictions, probabilities, strict=True))


def branch_choices(planner, likelihoods, readings, options, root_totals):
    totals = [planner.mass(states) for states in likelihoods]
    choices = []
    for action in options:
        robust = [0., 0.]
        specific = [0., 0.]
        for outcome in (0, 1):
            conditioned = [planner.branch(states, readings, action, outcome)[0] for states in likelihoods]
            if not conditioned[0]:
                assert not conditioned[1]
                continue
            probabilities = [planner.forecast(states) for states in conditioned]
            combined = midpoint(*probabilities)
            for index, (states, q) in enumerate(zip(conditioned, probabilities, strict=True)):
                joint_mass = planner.mass(states) / root_totals[index]
                robust[index] += joint_mass * brier_risk(combined, q)
                specific[index] += joint_mass * brier_risk(q, q)
        choices.append((action, robust, specific))
    assert all(total > 0 for total in totals)
    return choices


def robust_plan(planner, priors, options):
    all_roots = []
    oracle = [float("inf"), float("inf")]
    root_totals = [planner.mass(states) for states in priors]
    for first in options:
        following = [action for action in options if action != first]
        available = []
        for outcome in (0, 1):
            posterior, readings = zip(*(planner.branch(states, (), first, outcome) for states in priors), strict=True)
            assert readings[0] == readings[1]
            if posterior[0]:
                available.append(branch_choices(planner, posterior, readings[0], following, root_totals))
            else:
                assert not posterior[1]
                available.append([(following[0], [0., 0.], [0., 0.])])
        for i in range(2):
            oracle[i] = min(oracle[i], sum(min(entry[2][i] for entry in branch) for branch in available))
        all_roots.append((first, available))
    policies = []
    for first, (negative, positive) in all_roots:
        for no, yes in product(negative, positive):
            regret = [a + b - v for a, b, v in zip(no[1], yes[1], oracle, strict=True)]
            policies.append((max(regret), first, (no[0], yes[0]), regret))
    _, first, next_actions, regret = min(policies, key=lambda plan: round(plan[0], 11))
    return first, next_actions, regret


def evidence_class(receipt, binding):
    return next((str(outcome) for action, outcome in receipt if action == binding), "unread")


def calibrate(report, binding):
    examples = {name: [] for name in (*EVIDENCE_CLASSES, "all")}
    for row in report["rows"]:
        observed = ((row["first"]["composed"], row["afterFirst"]["composed"]["value"]),
                    (row["afterFirst"]["composed"]["following"], row["afterSecond"]["composed"]))
        paired = list(zip(row["forecasts"]["composed"], row["forecasts"]["pairs"], row["labels"], strict=True))
        examples[evidence_class(observed, binding)].extend(paired)
        examples["all"].extend(paired)
    coefficients = {}
    for name, values in examples.items():
        squared = sum((neural - direct) ** 2 for direct, neural, _ in values)
        numerator = sum((neural - direct) * (truth - direct) for direct, neural, truth in values)
        coefficients[name] = {"weight": min(1., max(0., numerator / squared)) if squared else 0., "queries": len(values)}
    return coefficients


def blend(direct, learned, weight):
    return [p + weight * (q - p) for p, q in zip(direct, learned, strict=True)]


def reweighted(states, weights):
    return [(bits, mass * weights[family] / EXPANDED_PRIORS[family], family) for bits, mass, family in states]


def capture(tools, counts, history, measured, frozen, number):
    visible, records = initial_reads(tools, counts, number)
    witness, target = witnessed_target(number)
    queries = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    native = sorted((*source_candidates(visible), *(4 * witness + cell for cell in next_cells(CELLS, set(visible[witness])))))
    unavailable = Random(f"rtm/489/approved/{number}").choice(METERS) if number % 3 == 0 else None
    meters = tuple(channel for channel in METERS if channel != unavailable)
    allowed = (*native, *meters)
    assert not set(allowed).intersection(queries)
    planner = Planning(measured, queries)
    low = competing_states(history, visible, EXPANDED_PRIORS, EXPANDED)
    high = reweighted(low, GUARD_PRIORS)
    mid = reweighted(low, {family: (weight + GUARD_PRIORS[family]) / 2 for family, weight in EXPANDED_PRIORS.items()})
    legacy = Planning(frozen, queries)
    controls = {"low": (low, planner, allowed), "mid": (mid, planner, allowed), "high": (high, planner, allowed),
                "frozen_meter": (competing_states(history, visible), legacy, meters)}
    first, continuation, regret = robust_plan(planner, (low, high), allowed)
    own_choices = {arm: plan.best(states, (), candidates, paired=candidates)[0] for arm, (states, plan, candidates) in controls.items()}
    row = {"world": number, "target": target, "queries": queries, "allowed": allowed, "approvedMeters": meters,
           "initial": [record.__dict__ for record in records], "first": {"robust": first, **own_choices},
           "robustContinuation": continuation, "conditionalRegrets": regret}
    return row, controls, visible, records


def plan_followup(db, tools, counts, ledger, row, controls, visible, records):
    number = row["world"]
    observed = {}
    for arm, action in row["first"].items():
        result = perform(db, tools, counts, ledger, number, action, f"first-{number}-{arm}")
        if arm == "robust":
            following = row["robustContinuation"][result]
        else:
            states, planner, allowed = controls[arm]
            states, history = planner.branch(states, (), action, result)
            following, _ = planner.best(states, history, tuple(candidate for candidate in allowed if candidate != action))
        assert action != following and following in row["allowed"]
        observed[arm] = {"value": result, "following": following}
    return {**row, "afterFirst": observed}, controls, visible, records


def predict_after(planner, states, receipt):
    history = ()
    for action, value in receipt:
        states, history = planner.branch(states, history, action, value)
    return planner.forecast(states)


def adaptive_reader(controls, models, visible, records, receipt, binding, weights):
    low, planner, _ = controls["low"]
    high = controls["high"][0]
    direct = predict_after(planner, low, receipt)
    robust = midpoint(direct, predict_after(planner, high, receipt))
    neural = neural_forecasts(models, planner, visible, records, receipt, EXPANDED_PRIORS)
    learned = neural["pairs"]
    group = evidence_class(receipt, binding)
    return {"robust": robust, "matched_direct": direct, **neural,
            "conditional_adapter": blend(direct, learned, weights[group]["weight"]),
            "fixed_adapter": blend(direct, learned, weights["all"]["weight"])}


def finish(db, tools, counts, ledger, models, binding, weights, row, controls, visible, records):
    number = row["world"]
    forecasts, after = {}, {}
    for arm, step in row["afterFirst"].items():
        action = step["following"]
        result = perform(db, tools, counts, ledger, number, action, f"second-{number}-{arm}")
        after[arm] = result
        prefix = (row["first"][arm], step["value"])
        receipt = (prefix, (action, result))
        if arm == "robust":
            forecast = adaptive_reader(controls, models, visible, records, receipt, binding, weights)
            corrupted = adaptive_reader(controls, models, visible, records, (prefix, (action, 1 - result)), binding, weights)
            confirmed = perform(db, tools, counts, ledger, number, action, f"recheck-{number}-{arm}")
            assert confirmed == result and adaptive_reader(controls, models, visible, records, (prefix, (action, confirmed)),
                                                          binding, weights) == forecast
            forecasts.update(forecast)
        else:
            states, planner, _ = controls[arm]
            forecasts[arm] = predict_after(planner, states, receipt)
    return {**row, "afterSecond": after, "forecasts": forecasts, "changedOnCorrection": corrupted != forecast,
            "evidenceClass": evidence_class(((row["first"]["robust"], row["afterFirst"]["robust"]["value"]),
                                             (row["afterFirst"]["robust"]["following"], after["robust"])), binding)}


def summarize(rows):
    cohorts = defaultdict(list)
    for row in rows:
        errors = {method: mean((p - label) ** 2 for p, label in zip(values, row["labels"], strict=True))
                  for method, values in row["forecasts"].items()}
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for key in ("all", row["group"], row["parser"], transport, f"target/{row['target']}"):
            cohorts[key].append(errors)
    scores = {name: {method: mean(case[method] for case in cases) for method in cases[0]} for name, cases in cohorts.items()}
    intervals = {name: confidence_interval([case[name] - case["robust"] for case in cohorts["all"]]) for name in CONTROLS}
    total = scores["all"]
    strongest = min(CONTROLS, key=total.get)
    gates = {"sameBudgetGain": total[strongest] - total["robust"] >= .01, "pairedInterval": intervals[strongest][0] > 0,
             "boundedGroups": all(values["robust"] - values[name] <= .005 for group, values in scores.items()
                                  if group != "all" for name in CONTROLS)}
    adapter = all(total[name] - total["conditional_adapter"] >= .01 for name in ("matched_direct", "fixed_adapter"))
    return scores, intervals, gates, adapter


def run(release, frozen_path, development_path, weights):
    torch.set_num_threads(1)
    archived = frozen_path.read_bytes()
    source = json.loads(archived)
    assert source["run"] == 484 and source["accepted"]
    frozen = source["jointCalibration"]
    measured, masks = extrapolate(frozen)
    developed = development_path.read_bytes()
    development = json.loads(developed)
    assert development["run"] == 486 and development["calibrationSha256"] == sha256(archived).hexdigest()
    binding = binding_channel(frozen)
    coefficients = calibrate(development, binding)
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    assert training["weightSha256"] == development["weightSha256"]
    history = HistoricalPolicies([partial_world("development", index) for index in range(DEVELOPMENT)])
    ordered = ["persistent", "composed"] * 48 + ["independent"] * 64 + [f"reverse/{index % 3}" for index in range(48)] + ["triple"] * 32
    Random("rtm/489/fresh-held-order").shuffle(ordered)
    worlds = range(START, START + len(ordered))
    counts, ledger = Counter(), []
    with TemporaryDirectory() as directory:
        path = Path(directory) / "configuration.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            install(db, worlds, family_of=lambda number: ordered[number - START])
            with (http_tool(partial(provider, path), published=API, endpoint=ROUTE) as http,
                  mcp_tool(__file__, arguments=(str(path),)) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                initial = [capture(tools, counts, history, measured, frozen, number) for number in worlds]
                commitment = seal([row for row, *_ in initial])
                prepared = [plan_followup(db, tools, counts, ledger, *item) for item in initial]
                second = seal([row for row, *_ in prepared])
                rows = [finish(db, tools, counts, ledger, models, binding, coefficients, *item) for item in prepared]
                forecast = seal(rows)
                for row in rows:
                    number = row["world"]
                    row["labels"] = [execute(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}") for point in row["queries"]]
                    row["group"] = ordered[number - START]
                    row["parser"] = "alternate_parsers" if is_alternate(number) else "original_parsers"
    assert len(ledger) == len(rows) * (2 * (1 + len(CONTROLS)) + 1)
    scores, intervals, gates, adapter = summarize(rows)
    return {"run": 489, "releaseCommit": release, "frozenSha256": sha256(archived).hexdigest(),
            "developmentSha256": sha256(developed).hexdigest(), "learnedMasks": masks, "bindingInstrument": binding,
            "conditionalWeights": coefficients, "weightSha256": training["weightSha256"], "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "actualTransportCalls": counts,
            "prospectiveCalls": Counter(ledger), "independentRechecks": len(rows), "decisionCommitment": commitment,
            "followupCommitment": second, "forecastCommitment": forecast, "scores": scores, "pairedIntervals": intervals,
            "gates": gates, "adapterGate": adapter, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(provider, Path(sys.argv[2])), name="Evidence-conditioned relation")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit", required=True)
        parser.add_argument("--frozen-calibration", type=Path, required=True)
        parser.add_argument("--development", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        args = parser.parse_args()
        print(json.dumps(run(args.release_commit, args.frozen_calibration, args.development, args.weights), separators=(",", ":"), sort_keys=True))
