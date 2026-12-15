"""Compare fixed and sequential quality checks on independently executed native references."""

import argparse
from functools import cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from pydantic import Field

import rtm_grouped_memory_training as grouped
import rtm_paired_route_acquisition as trial
import rtm_sequential_probe_control as sequential
import rtm_signed_route_transfer as signed
import rtm_third_field_acquisition as third

RUN = 561
NAMESPACE = "rtm/561/native-sequential-quality"
SCOPES_PER_PANEL, SCREEN_LIMIT = 16, 512
SCOPES = len(trial.PANELS) * SCOPES_PER_PANEL
FIXED_LABELS, FIXED_MATCHES = 66, 43
MODES = ("fixed", "sequential")
take = partial(third.take, namespace=NAMESPACE)


class Probe(trial.Probe):
    episode: int = Field(ge=0, lt=SCOPES * SCREEN_LIMIT)


API = {
    **trial.API,
    "info": {"title": "Native reference for sequential quality checks", "version": "1"},
    "paths": {third.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
        "schema": Probe.model_json_schema(),
    }}}}}},
}


@cache
def case(episode, namespace=NAMESPACE):
    scope = episode // SCREEN_LIMIT
    replicate, panel = divmod(scope, len(trial.PANELS))
    rng = Random(f"{namespace}/{episode}")
    initial = tuple(rng.randrange(2) for _ in range(3))
    policy = trial.law(initial, trial.RELIABILITY[panel], panel != 2)
    return replicate % len(signed.TOOLS), initial, rng.choices(range(16), weights=policy, k=1)[0]


def provider(*, episode, first_option, second_option, malformed, sequence, compatibility_option=False,
             namespace=NAMESPACE):
    point = 4 * compatibility_option + 2 * first_option + second_option
    assert point < 7
    kind, initial, mask = case(episode, namespace)
    rejected = initial[point] if point < 3 else third.bit(mask, trial.PROFILES.index(point))
    outcome = signed.native(kind, bool(malformed and rejected), episode * 256 + sequence)
    receipt = sha256(f"{namespace}/{episode}/{point}/{int(malformed)}/{sequence}/{outcome}".encode()).hexdigest()
    return {"rejected": outcome, "receipt": receipt}


def reference(call, episode, *, collect=take, screen_first=False):
    """Execute two approved checks when the initial contrasts differ."""
    initial = {}
    order = (1, 2, 0) if screen_first else (0, 1, 2)
    for point in order:
        if screen_first and point == 0 and initial[1]["rejected"] == initial[2]["rejected"]:
            break
        initial[point] = collect(call, episode, point, True, point)
    result = {"episode": episode, "initial": list(initial.values())}
    if len(initial) < 3:
        return result
    left, right = trial.contrasts(tuple(initial[point]["rejected"] for point in range(3)))
    if left != right:
        action = 0 if left > right else 1
        result["intervention"] = collect(call, episode, trial.PROFILES[action], True, 10)
        result["reference"] = collect(call, episode, trial.PROFILES[2], True, 20)
    return result


def decision(mode, labels, matches):
    if mode == "sequential":
        return sequential.qualification_decision(labels, matches)
    return matches >= FIXED_MATCHES if labels == FIXED_LABELS else None


def summary(decided, labels, matches, screened, calls):
    return {"approved": decided, "labels": labels, "matches": matches, "screened": screened,
            "physicalCalls": calls}


def check_scope(call, scope, *, observe=reference, modes=MODES):
    screened, decisions, pending = [], {}, list(modes)
    matches, labels, calls = 0, 0, 0
    for index in range(SCREEN_LIMIT):
        row = observe(call, scope * SCREEN_LIMIT + index)
        screened.append(row)
        calls += len(row["initial"])
        if "reference" not in row:
            continue
        labels += 1
        calls += 2
        matches += row["intervention"]["rejected"] == row["reference"]["rejected"]
        for mode in tuple(pending):
            result = decision(mode, labels, matches)
            if result is not None:
                decisions[mode] = summary(result, labels, matches, len(screened), calls)
                pending.remove(mode)
        if not pending:
            break
    for mode in pending:
        decisions[mode] = summary(False, labels, matches, len(screened), calls)
    return screened, decisions


def summarize(scopes):
    panels = {}
    for panel in trial.PANELS:
        subset = [record["decisions"] for record in scopes if record["panel"] == panel]
        modes = {}
        for mode in MODES:
            modes[mode] = {"approvals": sum(value[mode]["approved"] for value in subset),
                           "meanCalls": mean(value[mode]["physicalCalls"] for value in subset),
                           "meanLabels": mean(value[mode]["labels"] for value in subset)}
        savings = 1 - modes["sequential"]["meanCalls"] / modes["fixed"]["meanCalls"]
        deltas = [value["fixed"]["physicalCalls"] - value["sequential"]["physicalCalls"] for value in subset]
        panels[panel] = {**modes, "pairedCallSavings": mean(deltas),
                         "pairedSavingsInterval": grouped.confidence_interval(deltas), "savedFraction": savings}
    return panels


def evaluate(calls, release):
    scopes = []
    for scope in range(SCOPES):
        replicate, panel = divmod(scope, len(trial.PANELS))
        transport = ("openapi", "mcp")[(replicate // 4 + replicate) % 2]
        screened, decisions = check_scope(calls[transport], scope)
        scopes.append({"scope": scope, "panel": trial.PANELS[panel], "tool": signed.TOOLS[replicate % len(signed.TOOLS)],
                       "transport": transport, "screened": screened, "decisions": decisions})
    return {"run": RUN, "release": release, "controlSeal": grouped.seal(scopes),
            "summary": summarize(scopes), "scopes": scopes}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(provider, name="Sequential native reference", structured=True, payload_model=Probe)
        return
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            archived = json.load(handle)
        result = evaluate(dict.fromkeys(("openapi", "mcp"), lambda request: provider(**request)), archived["release"])
        assert json.loads(json.dumps(result)) == archived
        print(json.dumps({"verifiedScopes": len(result["scopes"]), "controlSeal": result["controlSeal"]}, sort_keys=True))
        return
    with (grouped.http_tool(provider, published=API, endpoint=third.ROUTE, structured=True) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate({"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
