"""Test compositional sensor signatures and frozen internal memory on new tool worlds."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import partial
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from rtm_competing_relation_probes import (
    REVERSALS,
    competing_states,
    conditioned_families,
)
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_learned_competing_readout import FROZEN, neural_nominal
from rtm_learned_source_acquisition import HistoricalPolicies, observation, seal
from rtm_measured_relation_conditions import (
    initial_reads,
    install,
    resolve,
    witnessed_target,
)
from rtm_measured_relation_followup import METERS, PATTERNS, Planning, perform
from rtm_partial_source_transfer import ARCHITECTURES, partial_world
from rtm_source_reading_plan import confidence_interval, source_candidates
from rtm_sparse_policy_transfer import CELLS, DEVELOPMENT, restore_training
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS, execute

HELD_START = 40000
CONTROLS = ("unchanged_sensor", "frozen_plan", "frozen_meter", "frozen_greedy")
GUARD_CONTROLS = ("original_composed", "binding_first", "frozen_meter", "frozen_greedy")
COMBINED = {"combine/" + "".join(map(str, axes)): axes for size in (2, 3) for axes in combinations(range(3), size)}
EXPANDED = {**REVERSALS, **COMBINED}
EXPANDED_PRIORS = {"persistent": .4, "independent": .2, **{f"reverse/{axis}": .1 for axis in range(3)},
                   **{name: .025 for name in COMBINED}}
GUARD_PRIORS = {family: .5 if family == "independent" else mass * .5 / .8 for family, mass in EXPANDED_PRIORS.items()}


def family_order(run):
    ordered = ["persistent", "composed", "independent"] * 64 + [f"reverse/{axis % 3}" for axis in range(64)] + ["triple"] * 32
    Random(f"rtm/{run}/fresh-held-order").shuffle(ordered)
    return ordered


def extrapolate(calibration):
    def marginals(weights):
        return [sum(pattern[i] * mass for pattern, mass in zip(PATTERNS, weights, strict=True)) for i in range(len(METERS))]

    reference = calibration["persistent"]
    anchor = marginals(reference)
    masks = {axis: [int(abs(p - q) >= .5) for p, q in zip(anchor, marginals(calibration[f"reverse/{axis}"]), strict=True)]
             for axis in range(3)}
    variants = {}
    for name, axes in COMBINED.items():
        shift = tuple(sum(masks[axis][i] for axis in axes) % 2 for i in range(len(METERS)))
        variants[name] = [reference[PATTERNS.index(tuple(b ^ mask for b, mask in zip(pattern, shift, strict=True)))]
                          for pattern in PATTERNS]
        assert abs(sum(variants[name]) - 1) < 1e-12
    return {**calibration, **variants}, {str(axis): [METERS[i] for i, delta in enumerate(mask) if delta] for axis, mask in masks.items()}


def binding_channel(calibration):
    gaps = {}
    for index, channel in enumerate(METERS):
        positive = {name: sum(mass for pattern, mass in zip(PATTERNS, weights, strict=True) if pattern[index])
                    for name, weights in calibration.items()}
        detached = positive.pop("independent")
        gaps[channel] = max(min(positive.values()) - detached, detached - max(positive.values()))
    return max(METERS, key=gaps.get)


def capture(tools, counts, calibration, history, number, priors, binding):
    visible, records = initial_reads(tools, counts, number)
    witness, target = witnessed_target(number)
    queries = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    native = tuple(sorted((*source_candidates(visible), *(4 * witness + cell for cell in next_cells(CELLS, set(visible[witness]))))))
    assert not set(native).intersection(queries)
    all_options = (*native, *METERS)
    original = competing_states(history, visible)
    expanded = competing_states(history, visible, priors, EXPANDED)
    methods = {
        "composed": (expanded, Planning(calibration["composed"], queries), all_options),
        "frozen_meter": (original, Planning(calibration["frozen"], queries), METERS),
        "frozen_greedy": (original, Planning(calibration["frozen"], queries), METERS),
    }
    if binding is None:
        methods["frozen_plan"] = (original, Planning(calibration["frozen"], queries), all_options)
        methods["unchanged_sensor"] = (expanded, Planning(calibration["unchanged_sensor"], queries), all_options)
    else:
        ordinary = competing_states(history, visible, EXPANDED_PRIORS, EXPANDED)
        planner = Planning(calibration["composed"], queries)
        methods["original_composed"] = (ordinary, planner, all_options)
        methods["binding_first"] = (ordinary, planner, (binding,))
    choices = {name: planner.best(states, (), options, paired=options if name != "frozen_greedy" else None)[0]
               for name, (states, planner, options) in methods.items()}
    row = {"world": number, "target": target, "queries": queries, "first": choices, "approvedNative": native,
           "initial": [record.__dict__ for record in records]}
    return row, methods, visible, records


def plan_next(db, tools, counts, ledger, row, methods, visible, records):
    number = row["world"]
    steps = {}
    for name, action in row["first"].items():
        states, planner, options = methods[name]
        value = perform(db, tools, counts, ledger, number, action, f"first-{number}-{name}")
        posterior, readings = planner.branch(states, (), action, value)
        if name == "frozen_greedy":
            approved = row["approvedNative"]
        elif name == "binding_first":
            approved = tuple(other for other in (*row["approvedNative"], *METERS) if other != action)
        else:
            approved = tuple(other for other in options if other != action)
        following, _ = planner.best(posterior, readings, approved)
        assert following in approved and following != action
        steps[name] = {"value": value, "following": following}
    return {**row, "afterFirst": steps}, methods, visible, records


def neural_forecasts(models, planner, visible, records, receipt, priors):
    observed = [points.copy() for points in visible]
    evidence = list(records)
    readings = []
    for index, (action, value) in enumerate(receipt):
        if isinstance(action, int):
            kind, cell = divmod(action, 4)
            observed[kind][cell] = value
            evidence.append(observation(f"probe-{index}", kind, cell, 1, value))
        else:
            readings.append((action, value))
    output = {}
    for name, memory in models.items():
        nominal = neural_nominal(memory, evidence, observed)
        states = conditioned_families(nominal, observed, (None,) * 8, priors, EXPANDED)
        context = ()
        for sensor, value in readings:
            states, context = planner.branch(states, context, sensor, value)
        output[name] = planner.forecast(states)
    return output


def finish(db, tools, counts, ledger, models, priors, row, methods, visible, records):
    number = row["world"]
    output, values = {}, {}
    for name, step in row["afterFirst"].items():
        states, planner, _ = methods[name]
        first = row["first"][name]
        posterior, readings = planner.branch(states, (), first, step["value"])
        action = step["following"]
        result = perform(db, tools, counts, ledger, number, action, f"second-{number}-{name}")
        terminal, _ = planner.branch(posterior, readings, action, result)
        values[name] = result
        output[name] = planner.forecast(terminal)
        if name == "composed":
            receipt = ((first, step["value"]), (action, result))
            output.update(neural_forecasts(models, planner, visible, records, receipt, priors))
            changed = planner.forecast(planner.branch(posterior, readings, action, 1 - result)[0]) != output[name]
            corrupted = neural_forecasts(models, planner, visible, records, (receipt[0], (action, 1 - result)), priors)
            neural_changed = corrupted["pairs"] != output["pairs"]
            confirmed = perform(db, tools, counts, ledger, number, action, f"recheck-{number}-{name}")
            assert result == confirmed and planner.forecast(planner.branch(posterior, readings, action, confirmed)[0]) == output[name]
            recovered = neural_forecasts(models, planner, visible, records, (receipt[0], (action, confirmed)), priors)
            assert all(output[arm] == recovered[arm] for arm in models)
    return {**row, "afterSecond": values, "forecasts": output, "changedOnCorrection": changed,
            "neuralChangedOnCorrection": neural_changed}


def summarize(rows, guarded=False):
    cohorts = defaultdict(list)
    for row in rows:
        loss = {name: mean((p - label) ** 2 for p, label in zip(values, row["labels"], strict=True))
                for name, values in row["forecasts"].items()}
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for group in ("all", row["group"], transport, f"target/{row['target']}"):
            cohorts[group].append(loss)
    scores = {group: {name: mean(row[name] for row in cohort) for name in cohort[0]} for group, cohort in cohorts.items()}
    controls = GUARD_CONTROLS if guarded else CONTROLS
    intervals = {control: confidence_interval([row[control] - row["composed"] for row in cohorts["all"]]) for control in controls}
    pooled = scores["all"]
    strongest = min((name for name in controls if name != "original_composed"), key=pooled.get)
    gates = {"bestEqualBudgetGain": pooled[strongest] - pooled["composed"] >= .01,
             "boundedGroupRegression": all(values["composed"] - values[name] <= .005 for group, values in scores.items()
                                           if group != "all" for name in controls),
             "pairedInterval": intervals[strongest][0] > 0}
    if guarded:
        independent = scores["independent"]
        gates["detachedImproved"] = independent["original_composed"] - independent["composed"] >= .01
        gates["pooledComparedToOriginal"] = pooled["composed"] - pooled["original_composed"] <= .005
    neural_gate = all(pooled[arm] - pooled["pairs"] >= .01 for arm in ("composed", "events"))
    return scores, intervals, gates, neural_gate


def evaluate(release, frozen_path, weights, *, guarded=False):
    torch.set_num_threads(1)
    archived = frozen_path.read_bytes()
    source = json.loads(archived)
    assert source["run"] == 484 and source["accepted"]
    frozen = source["jointCalibration"]
    composed, masks = extrapolate(frozen)
    calibration = {"composed": composed, "unchanged_sensor": {**frozen, **{name: frozen["persistent"] for name in COMBINED}},
                   "frozen": frozen}
    binding = binding_channel(frozen) if guarded else None
    priors = GUARD_PRIORS if guarded else EXPANDED_PRIORS
    models, training = restore_training(weights, FROZEN, ARCHITECTURES)
    history = HistoricalPolicies([partial_world("development", index) for index in range(DEVELOPMENT)])
    counts, ledger = Counter(), []
    run = 488 if guarded else 486
    held = family_order(run)
    start = HELD_START + 20000 * int(guarded)
    worlds = range(start, start + len(held))
    with TemporaryDirectory() as directory:
        database = Path(directory) / "configuration.sqlite3"
        with closing(sqlite3.connect(database)) as db:
            install(db, worlds, family_of=lambda number: held[number - start])
            with (http_tool(partial(resolve, database, alternate=True), published=API, endpoint=ROUTE) as http,
                  mcp_tool(__file__, arguments=(str(database),)) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                prepared = [capture(tools, counts, calibration, history, number, priors, binding) for number in worlds]
                first = seal([row for row, *_ in prepared])
                planned = [plan_next(db, tools, counts, ledger, *items) for items in prepared]
                second = seal([row for row, *_ in planned])
                rows = [finish(db, tools, counts, ledger, models, priors, *items) for items in planned]
                forecasts = seal(rows)
                for row in rows:
                    number = row["world"]
                    row["labels"] = [execute(tools, counts, number, *divmod(point, 4), 1, f"held-{number}-{point}") for point in row["queries"]]
                    row["group"] = held[number - start]
    assert len(ledger) == len(rows) * (2 * (1 + len(CONTROLS)) + 1)
    result, intervals, gates, neural_gate = summarize(rows, guarded)
    return {"run": run, "releaseCommit": release, "calibrationSha256": sha256(archived).hexdigest(), "learnedMasks": masks,
            "prior": priors, "bindingInstrument": binding,
            "weightSha256": training["weightSha256"], "worlds": len(rows), "heldRequests": sum(len(row["labels"]) for row in rows),
            "actualCallsByTransport": counts, "prospectiveCalls": Counter(ledger), "independentRechecks": len(rows),
            "decisionCommitment": first, "followupCommitment": second, "forecastCommitment": forecasts,
            "scores": result, "pairedIntervals": intervals, "gates": gates, "neuralGate": neural_gate,
            "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2]), alternate=True), name="Composable measurement of active relationship")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit", required=True)
        parser.add_argument("--frozen-calibration", type=Path, required=True)
        parser.add_argument("--weights", type=Path, required=True)
        parser.add_argument("--prioritize-detachment", action="store_true")
        args = parser.parse_args()
        print(json.dumps(evaluate(args.release_commit, args.frozen_calibration, args.weights, guarded=args.prioritize_detachment),
                         separators=(",", ":"), sort_keys=True))
