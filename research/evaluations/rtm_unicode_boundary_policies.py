"""Verify the value of a boundary probe against actual inclusive and exclusive tools."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve
from rtm_schema_text_limits import GRID, HELD, TEXT_PATH, ScopeTrial, open_tools
from rtm_unicode_contrasts import POLICIES, TOKENS, contrasts, dimensions
from rtm_unicode_equal_calls import INCLUSIVE_HYPOTHESES, WIDTHS, Provider, control_policy, report, rtm_policy


ALL_HYPOTHESES = (*INCLUSIVE_HYPOTHESES, *((axis, True) for axis in range(len(POLICIES))))
CAPACITY = 7


def held_at_boundary(axis, excluded):
    ranges = tuple((min(values), max(values)) for values in zip(*WIDTHS, strict=True))
    eligible = set()
    for depth in range(1, 4):
        for prefix in product(TOKENS, repeat=depth):
            for extra in range(CAPACITY):
                candidate = "".join(prefix) + "y"*extra
                if candidate in excluded:
                    continue
                values = dimensions(candidate)
                if values[axis] == CAPACITY and all(low <= value <= high
                                                    for value, (low, high) in zip(values, ranges, strict=True)):
                    eligible.add(candidate)
    selected = sorted(eligible, key=lambda text: sha256(text.encode()).digest())[:12]
    assert len(selected) == 12
    return tuple(selected)


def score_policy(reader, writer, scope, tool, held, *, inclusive):
    rtm = rtm_policy(reader, writer, scope, Provider(tool), held)
    all_rules = control_policy(Provider(tool), held, ALL_HYPOTHESES)
    single_boundary = control_policy(Provider(tool), held)
    provider = Provider(tool)
    provider.at(CAPACITY)
    outcomes = tuple(provider.invoke(text) for text in held)
    assert set(outcomes[-12:]) == {int(not inclusive)}, outcomes
    return {"heldOut": len(outcomes), "correctBoundaryOutcomes": len(outcomes[-12:]),
            "rtm": report(*rtm, outcomes), "directBoth": report(*all_rules, outcomes),
            "directInclusive": report(*single_boundary, outcomes)}, outcomes


def run(checkpoint, weights):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory(prefix="rtm-unicode-boundaries-")))
        tools = {True: open_tools(stack), False: open_tools(stack, inclusive=False)}
        scopes = {}
        for name in POLICIES:
            schema = tools[True][name][0]
            assert schema.digest == tools[False][name][0].digest
            typed = ToolSchema(schema.document, text_length_paths=[TEXT_PATH])
            for inclusive in (True, False):
                alias = "inclusive" if inclusive else "exclusive"
                scopes[inclusive, name] = ScopeTrial(f"{alias}-{name}", typed, rich=True)
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [scope.declaration() for scope in scopes.values()]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        config = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", manifest)
        pairs = contrasts()
        training_text = {text for text, _ in GRID}
        results, paired_flips = {}, {}
        with serve(root, config, root / "journal.sqlite3", viewer, executor, startup_timeout=180) as (_, reader, writer):
            for axis, name in enumerate(POLICIES):
                previously_held = (*HELD, *(text for pair in pairs[name] for text in pair))
                boundary = held_at_boundary(axis, training_text | set(previously_held))
                held = (*previously_held, *boundary)
                paired = []
                for inclusive in (True, False):
                    scope = scopes[inclusive, name]
                    results[scope.name], outcomes = score_policy(reader, writer, scope, tools[inclusive][name], held,
                                                               inclusive=inclusive)
                    paired.append(outcomes)
                changed = sum(first != second for first, second in zip(*paired, strict=True))
                assert changed == sum(dimensions(text)[axis] == CAPACITY for text in held)
                paired_flips[name] = changed
    accepted = all(
        (first := result["rtm"]["trainingCallsAtComplete"]) is not None
        and (second := result["directBoth"]["trainingCallsAtComplete"]) is not None and first <= second
        and all(row["covered"] == row["correct"] for row in result["rtm"]["byInterventionBudget"])
        for result in results.values()
    )
    return {"run": 416, "accepted": accepted, "pairedOutcomeFlips": paired_flips,
            "approvedCustomerCases": 0, "scopes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights), indent=2, allow_nan=False))
