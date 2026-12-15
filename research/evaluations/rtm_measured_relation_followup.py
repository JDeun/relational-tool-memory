"""Compare adaptive tool and sensor sequences at a shared physical call budget."""

import argparse
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from functools import cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from rtm_competing_relation_probes import competing_states, joint
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_learned_source_acquisition import HistoricalPolicies, seal
from rtm_measured_relation_conditions import (
    CALIBRATION,
    CHANNELS,
    GROUPS,
    HELD_FAMILIES,
    calibration_cases,
    initial_reads,
    install,
    measure,
    resolve,
    true_family,
    witnessed_target,
)
from rtm_partial_source_transfer import partial_world
from rtm_source_reading_plan import confidence_interval, predict, source_candidates
from rtm_sparse_policy_transfer import CELLS, DEVELOPMENT
from rtm_two_step_policy_transfer import next_cells
from rtm_workload_probe_transport import API, ROUTE, TRANSPORTS, execute

HELD_START = 20000
METERS = tuple(CHANNELS)
PATTERNS = tuple(product((0, 1), repeat=len(METERS)))
CONTROLS = ("native", "meter", "greedy")
ARMS = ("adaptive", *CONTROLS)


def family_order(run):
    if run == 484:
        order = list(HELD_FAMILIES)
    else:
        order = ["persistent"] * 48 + [family for family in GROUPS[1:4] for _ in range(32)] + ["composed", "independent"] * 48
    Random(f"rtm/{run}/unseen-configuration-order").shuffle(order)
    return order


def learn_joint(calibration):
    examples = [(family_probabilities, PATTERNS.index(tuple(readings[name] for name in METERS)))
                for family_probabilities, readings, _ in calibration]
    probabilities = {name: [1 / len(PATTERNS)] * len(PATTERNS) for name in GROUPS}
    for _ in range(12):
        counts = {name: [.125] * len(PATTERNS) for name in GROUPS}
        for prior, index in examples:
            weights = {name: prior[name] * probabilities[name][index] for name in GROUPS}
            total = sum(weights.values())
            for name, mass in weights.items():
                counts[name][index] += mass / total
        probabilities = {name: [count / sum(table) for count in table] for name, table in counts.items()}
    return probabilities


class Planning:
    def __init__(self, model, points):
        self.model = model
        self.points = points

    @cache
    def reading_probability(self, history, action):
        relevant = [i for i, pattern in enumerate(PATTERNS) if all(pattern[index] == value for index, value in history)]
        return {family: sum(table[i] * PATTERNS[i][action] for i in relevant) / sum(table[i] for i in relevant)
                for family, table in self.model.items()}

    def branch(self, states, history, action, value):
        if isinstance(action, int):
            return [state for state in states if state[0][action] == value], history
        index = METERS.index(action)
        chance = self.reading_probability(history, index)
        changed = [(bits, mass * (chance[family] if value else 1 - chance[family]), family) for bits, mass, family in states]
        return changed, tuple(sorted((*history, (index, value))))

    @staticmethod
    def mass(states):
        return sum(mass for _, mass, _ in states)

    def forecast(self, states):
        return predict(joint(states), self.points)

    def risk(self, states):
        return mean(p * (1 - p) for p in self.forecast(states))

    def action_loss(self, states, history, action, following):
        denominator = self.mass(states)
        loss = 0.
        for value in (0, 1):
            conditioned, readings = self.branch(states, history, action, value)
            if conditioned:
                if following:
                    _, next_risk = self.best(conditioned, readings, following)
                else:
                    next_risk = self.risk(conditioned)
                loss += self.mass(conditioned) / denominator * next_risk
        return loss

    def best(self, states, history, options, *, paired=None):
        losses = [self.action_loss(states, history, action, tuple(next_action for next_action in (paired or ())
                                                              if next_action != action)) for action in options]
        selected = min(range(len(options)), key=lambda index: (round(losses[index], 11), index))
        return options[selected], losses[selected]


def capture(tools, counts, model, history, number):
    visible, observations = initial_reads(tools, counts, number)
    witness, target = witnessed_target(number)
    points = [4 * target + cell for cell in CELLS if cell not in visible[target]]
    native = tuple(sorted((*source_candidates(visible), *(4 * witness + cell for cell in next_cells(CELLS, set(visible[witness]))))))
    assert not set(native).intersection(points)
    options = {"adaptive": (*native, *METERS), "native": native, "meter": METERS, "greedy": METERS}
    states = competing_states(history, visible)
    planner = Planning(model, points)
    first = {name: planner.best(states, (), choices, paired=choices if name != "greedy" else None)[0]
             for name, choices in options.items()}
    row = {"world": number, "initial": [record.__dict__ for record in observations], "queries": points, "target": target,
           "first": first, "nativeOptions": native, "allowedMeter": METERS, "initialForecast": planner.forecast(states)}
    return row, states, planner, options


def perform(db, tools, counts, ledger, number, action, marker):
    if isinstance(action, str):
        ledger.append("meter")
        return measure(db, number, action)
    ledger.append("native")
    return execute(tools, counts, number, *divmod(action, 4), 1, marker)


def select_second(db, tools, counts, ledger, row, states, planner, options):
    number = row["world"]
    entries = {}
    for method, action in row["first"].items():
        value = perform(db, tools, counts, ledger, number, action, f"first-{number}-{method}")
        posterior, reading = planner.branch(states, (), action, value)
        permitted = options["native"] if method == "greedy" else tuple(c for c in options[method] if c != action)
        following, _ = planner.best(posterior, reading, permitted)
        assert following in permitted and following != action
        entries[method] = {"value": value, "following": following}
    return {**row, "afterFirst": entries}, states, planner


def finish(db, tools, counts, ledger, row, states, planner):
    number = row["world"]
    forecasts = {}
    readings = {}
    for method, entry in row["afterFirst"].items():
        posterior, history = planner.branch(states, (), row["first"][method], entry["value"])
        action = entry["following"]
        result = perform(db, tools, counts, ledger, number, action, f"second-{number}-{method}")
        readings[method] = result
        forecasts[method] = planner.forecast(planner.branch(posterior, history, action, result)[0])
        if method == "adaptive":
            alternate = planner.branch(posterior, history, action, 1 - result)[0]
            changed = planner.forecast(alternate) != forecasts[method]
            reread = perform(db, tools, counts, ledger, number, action, f"recheck-{number}-{method}")
            assert reread == result and planner.forecast(planner.branch(posterior, history, action, reread)[0]) == forecasts[method]
    return {**row, "afterSecond": readings, "forecasts": forecasts, "changedOnCorrection": changed}


def summarize(rows):
    cohorts = defaultdict(list)
    for row in rows:
        forecasts = {**row["forecasts"], "initial": row["initialForecast"]}
        score = {method: mean((p - y) ** 2 for p, y in zip(values, row["labels"], strict=True))
                 for method, values in forecasts.items()}
        transport = TRANSPORTS[(row["world"] + row["target"]) % 2]
        for group in ("all", row["group"], transport, f"target/{row['target']}"):
            cohorts[group].append(score)
    scores = {group: {method: mean(case[method] for case in cases) for method in cases[0]} for group, cases in cohorts.items()}
    intervals = {control: confidence_interval([case[control] - case["adaptive"] for case in cohorts["all"]]) for control in CONTROLS}
    gates = {"sameBudgetGain": all(scores["all"][name] - scores["all"]["adaptive"] >= .01 for name in CONTROLS),
             "boundedGroupRegression": all(values["adaptive"] - values[name] <= .005 for group, values in scores.items()
                                           if group != "all" for name in CONTROLS),
             "pairedInterval": all(bounds[0] > 0 for bounds in intervals.values())}
    return scores, intervals, gates


def evaluate(release, frozen_path=None):
    alternate = frozen_path is not None
    run = 485 if alternate else 484
    held_start = HELD_START + 10000 * int(alternate)
    ordered = family_order(run)
    worlds = range(held_start, held_start + len(ordered))

    def family_of(number):
        return true_family(number) if number < held_start else ordered[number - held_start]

    history = HistoricalPolicies([partial_world("development", i) for i in range(DEVELOPMENT)])
    counts = Counter()
    call_types = []
    with TemporaryDirectory() as directory:
        database = Path(directory) / "configuration.sqlite3"
        with closing(sqlite3.connect(database)) as db:
            if alternate:
                calibration = frozen_path.read_bytes()
                reference = json.loads(calibration)
                assert reference["run"] == 484 and reference["accepted"]
                model = reference["jointCalibration"]
                binding = {"calibrationSha256": sha256(calibration).hexdigest(), "calibrationRun": reference["run"]}
                install(db, worlds, family_of=family_of)
            else:
                install(db, [*range(CALIBRATION), *worlds], family_of=family_of)
                model = learn_joint(calibration_cases(db, history))
                binding = {"calibrationWorlds": CALIBRATION}
            arguments = (str(database), "alternate") if alternate else (str(database),)
            with (http_tool(partial(resolve, database, alternate=alternate), published=API, endpoint=ROUTE) as http,
                  mcp_tool(__file__, arguments=arguments) as mcp):
                tools = dict(zip(TRANSPORTS, (http, mcp), strict=True))
                prepared = [capture(tools, counts, model, history, world) for world in worlds]
                decision = seal([row for row, *_ in prepared])
                next_steps = [select_second(db, tools, counts, call_types, *item) for item in prepared]
                followup = seal([row for row, *_ in next_steps])
                rows = [finish(db, tools, counts, call_types, *item) for item in next_steps]
                forecast = seal(rows)
                for row in rows:
                    world = row["world"]
                    row["labels"] = [execute(tools, counts, world, *divmod(point, 4), 1, f"held-{world}-{point}")
                                     for point in row["queries"]]
                    row["group"] = family_of(world)
    assert len(call_types) == len(rows) * (2 * len(ARMS) + 1)
    scores, intervals, gates = summarize(rows)
    return {"run": run, "releaseCommit": release, **binding, "worlds": len(rows),
            "heldRequests": sum(len(row["labels"]) for row in rows), "transportCalls": counts, "measurementAndProbeCalls": Counter(call_types),
            "callsPerArm": 2 * len(rows), "independentRechecks": len(rows), "decisionCommitment": decision,
            "followupCommitment": followup, "forecastCommitment": forecast, "jointCalibration": model,
            "scores": scores, "pairedIntervals": intervals, "gates": gates, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdio"]:
        stdio(partial(resolve, Path(sys.argv[2]), alternate=sys.argv[3:] == ["alternate"]), name="Measured relation follow-up")
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--release-commit", required=True)
        parser.add_argument("--frozen-calibration", type=Path)
        args = parser.parse_args()
        print(json.dumps(evaluate(args.release_commit, args.frozen_calibration), separators=(",", ":"), sort_keys=True))
