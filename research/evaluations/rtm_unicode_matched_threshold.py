"""Compare the trained service to an exact threshold enumerator given the same evidence."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve
from rtm_schema_text_limits import GRID, HELD, TEXT_PATH, ScopeTrial, exercise, open_tools
from rtm_unicode_contrasts import POLICIES, contrasts, dimensions


class MatchedTrial(ScopeTrial):
    def __init__(self, name, schema, held):
        super().__init__(name, schema, rich=True)
        self.held = frozenset(held)
        self.labels = {}
        self.limits = None
        self.candidates = None
        self.control = {}

    def record(self, writer, kind, **details):
        receipt = super().record(writer, kind, **details)
        if kind in {"observe", "probe"}:
            self.labels[details["point"]] = details["rejected"]
        if kind == "measure" and details["instrument"] == "limit":
            self.limits = tuple(details["values"])
        return receipt

    def proposal(self, text, measure):
        request = super().proposal(text, measure)
        if text in self.held and text not in self.control:
            if self.candidates is None:
                self.candidates = self.consistent_units()
            length = dimensions(text)
            limit = request[1]["measurements"]["limit"]
            votes = {int(length[index] > limit) for index in self.candidates}
            self.control[text] = votes.pop() if len(votes) == 1 else None
        return request

    def consistent_units(self):
        assert self.labels and len(self.limits) == len(GRID)
        return tuple(index for index in range(len(POLICIES)) if all(
            int(dimensions(GRID[point][0])[index] > self.limits[point]) == outcome
            for point, outcome in self.labels.items()))


def compare(reader, writer, rich, legacy, tool, held):
    schema, invoke, configure, measure = tool
    actuals = {}

    def capture(text):
        outcome = invoke(text)
        if text in rich.held:
            assert text in rich.control and text not in actuals
            actuals[text] = outcome
        return outcome

    summary, _ = exercise(reader, writer, (rich, legacy), (schema, capture, configure, measure), held)
    assert set(actuals) == rich.held == set(rich.control)
    control = {"covered": sum(value is not None for value in rich.control.values()),
               "correct": sum(rich.control[text] == outcome for text, outcome in actuals.items()),
               "brier": sum(((0.5 if rich.control[text] is None else rich.control[text]) - outcome)**2
                            for text, outcome in actuals.items()) / len(actuals),
               "consistentUnits": [POLICIES[index] for index in rich.candidates]}
    return {"rtm": summary[rich.name], "matchedThreshold": control}


def run(checkpoint, weights):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="rtm-unicode-threshold-")))
        tools = open_tools(stack)
        pairs = contrasts()
        trials = {}
        for name, (schema, *_) in tools.items():
            held = (*HELD, *(text for pair in pairs[name] for text in pair))
            assert len(set(held)) == len(held) == 40
            text_schema = ToolSchema(schema.document, text_length_paths=[TEXT_PATH])
            trials[name] = MatchedTrial(f"{name}-text", text_schema, held), ScopeTrial(f"{name}-length", schema, rich=False), held
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [scope.declaration() for rich, legacy, _ in trials.values()
                                                    for scope in (rich, legacy)]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        config = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        with serve(root, config, root / "journal.sqlite3", viewer, executor, startup_timeout=180) as (_, reader, writer):
            results = {name: compare(reader, writer, rich, legacy, tools[name], held)
                       for name, (rich, legacy, held) in trials.items()}
    gain = sum(row["matchedThreshold"]["brier"] - row["rtm"]["brier"] for row in results.values()) / len(results)
    accepted = gain > 0 and all(row["rtm"]["correct"] >= row["matchedThreshold"]["correct"] and
                                row["rtm"]["correct"] == row["rtm"]["covered"] for row in results.values())
    return {"run": 414, "accepted": accepted, "scopes": results, "balancedBrierGain": gain,
            "heldOut": sum(row["rtm"]["heldOut"] for row in results.values()), "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2, allow_nan=False))
