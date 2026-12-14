"""Compare separately acquired evidence at a fixed read and intervention budget."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve
from rtm_schema_text_limits import CATALOG, GRID, HELD, TEXT_PATH, ScopeTrial, open_tools
from rtm_unicode_contrasts import POLICIES, contrasts, dimensions


BUDGET = 4
SEEDS = tuple(GRID.index(("a"*size, limit)) for size in (4, 7) for limit in (5, 9))
WIDTHS = tuple(dimensions(text) for text, _ in GRID)
INCLUSIVE_HYPOTHESES = tuple((i, False) for i in range(len(POLICIES)))


class Provider:
    def __init__(self, tool):
        _, self.invoke, self.configure, self.measure = tool
        self.reads = 0
        self.configurations = 0

    def at(self, limit):
        assert self.configure(limit) == {"configured": True}
        self.configurations += 1

    def point(self, index):
        text, limit = GRID[index]
        self.at(limit)
        return self.invoke(text)

    def read(self, instrument):
        value = self.measure(instrument)
        self.reads += 1
        return value

    def channel(self, label):
        readings = {}
        for capacity in dict.fromkeys(state for _, state in GRID):
            self.at(capacity)
            readings[capacity] = self.read(label)
        return tuple(readings[state] for _, state in GRID)


def tokens(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def direct_ranking():
    purpose = tokens(CATALOG["purpose"])
    return sorted(CATALOG["channels"], key=lambda name: (-len(purpose & tokens(CATALOG["channels"][name])), name))


def probabilities(reader, scope, texts, readings):
    return [scope.answer(reader, scope.proposal(text, readings.__getitem__)).get("probability") for text in texts]


def rtm_policy(reader, writer, scope, provider, held):
    for point in SEEDS:
        scope.record(writer, "observe", point=point, rejected=provider.point(point))
    for _ in CATALOG["channels"]:
        plan = scope.plan(writer, "instrument-plan")
        if plan is None:
            break
        instrument = plan["instrument"]
        scope.record(writer, "measure", instrument=instrument, values=provider.channel(instrument),
                     plan_sha256=plan["plan_sha256"])
        scope.channels.append(instrument)
    training_reads = provider.reads
    provider.at(7)
    held_readings = {name: provider.read(name) for name in scope.channels}
    trials, choices = [probabilities(reader, scope, held, held_readings)], []
    for _ in range(BUDGET):
        plan = scope.plan(writer, "probe")
        if plan is not None:
            point = plan["point"]
            scope.record(writer, "probe", point=point, rejected=provider.point(point), plan_sha256=plan["plan_sha256"])
            choices.append(point)
        trials.append(probabilities(reader, scope, held, held_readings))
    return trials, {"instruments": scope.channels, "trainingReads": training_reads,
                    "heldReads": provider.reads - training_reads, "configurationCalls": provider.configurations,
                    "interventions": choices}


def exceeds(width, limit, exclude_equal):
    return int(width > limit or (exclude_equal and width == limit))


def vote(index, rules, readings):
    return tuple(exceeds(WIDTHS[index][axis], readings[index], exclusive) for axis, exclusive in rules)


def consistent(readings, evidence, hypotheses):
    return tuple(rule for rule in hypotheses
                 if all(vote(i, (rule,), readings)[0] == outcome for i, outcome in evidence.items()))


def best_point(readings, evidence, rules):
    options = []
    eligible_settings = {readings[index] for index in evidence}
    for index, width in enumerate(WIDTHS):
        if index in evidence or readings[index] not in eligible_settings:
            continue
        if not any(GRID[anchor][1] == GRID[index][1] and WIDTHS[anchor] != width for anchor in evidence):
            continue
        ones = sum(vote(index, rules, readings))
        if 0 < ones < len(rules):
            options.append((max(ones, len(rules) - ones), index))
    return min(options)[1] if options else None


def direct_predictions(rules, held, limit):
    results = []
    for text in held:
        width = dimensions(text)
        votes = {exceeds(width[axis], limit, exclusive) for axis, exclusive in rules}
        results.append(votes.pop() if len(votes) == 1 else None)
    return results


def control_policy(provider, held, hypotheses=INCLUSIVE_HYPOTHESES):
    evidence = {point: provider.point(point) for point in SEEDS}
    instrument, rules = None, ()
    channels = []
    for instrument in direct_ranking():
        readings = provider.channel(instrument)
        channels.append(instrument)
        rules = consistent(readings, evidence, hypotheses)
        if rules:
            break
    training_reads = provider.reads
    provider.at(7)
    limit = provider.read(instrument)
    trials, choices = [[None]*len(held)], []
    for _ in range(BUDGET):
        point = best_point(readings, evidence, rules)
        if point is not None:
            evidence[point] = provider.point(point)
            choices.append(point)
            rules = consistent(readings, evidence, hypotheses)
        trials.append(direct_predictions(rules, held, limit) if choices else trials[0])
    return trials, {"instruments": channels, "trainingReads": training_reads,
                    "heldReads": provider.reads - training_reads, "configurationCalls": provider.configurations,
                    "interventions": choices}


def scores(predictions, outcomes):
    results = []
    for row in predictions:
        results.append({"correct": sum(prob is not None and int(prob >= .5) == truth
                                       for prob, truth in zip(row, outcomes, strict=True)),
                        "covered": sum(prob is not None for prob in row),
                        "brier": sum(((0.5 if prob is None else prob) - truth)**2
                                     for prob, truth in zip(row, outcomes, strict=True)) / len(outcomes)})
    return results


def report(predictions, cost, outcomes):
    rows = scores(predictions, outcomes)
    complete = next((step for step, row in enumerate(rows) if row["correct"] == len(outcomes)), None)
    discovery_calls = None if complete is None else cost["trainingReads"] + complete
    return {**cost, "byInterventionBudget": rows, "firstCompleteBudget": complete,
            "trainingCallsAtComplete": discovery_calls}


def evaluate(reader, writer, scope, tool, holdout):
    rtm, rtm_cost = rtm_policy(reader, writer, scope, Provider(tool), holdout)
    direct, direct_cost = control_policy(Provider(tool), holdout)
    provider = Provider(tool)
    provider.at(7)
    outcomes = tuple(provider.invoke(text) for text in holdout)

    return {"heldOut": len(outcomes), "rtm": report(rtm, rtm_cost, outcomes),
            "direct": report(direct, direct_cost, outcomes)}


def run(checkpoint, weights):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="rtm-unicode-equal-calls-")))
        tools = open_tools(stack)
        scopes = {name: ScopeTrial(name, ToolSchema(tool[0].document, text_length_paths=[TEXT_PATH]), rich=True)
                  for name, tool in tools.items()}
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [scope.declaration() for scope in scopes.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        config = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        pairs = contrasts()
        with serve(root, config, root / "journal.sqlite3", viewer, executor, startup_timeout=180) as (_, reader, writer):
            results = {name: evaluate(reader, writer, scope, tools[name],
                                      (*HELD, *(text for pair in pairs[name] for text in pair)))
                       for name, scope in scopes.items()}
    savings = {}
    for name, result in results.items():
        first = result["rtm"]["trainingCallsAtComplete"]
        second = result["direct"]["trainingCallsAtComplete"]
        savings[name] = None if first is None or second is None else second - first
    accepted = (all(value is not None and value >= 0 for value in savings.values()) and any(savings.values())
                and all(row["covered"] == row["correct"] for result in results.values()
                        for row in result["rtm"]["byInterventionBudget"]))
    return {"run": 415, "accepted": accepted, "trainingCallSavings": savings, "scopes": results,
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2, allow_nan=False))
