import argparse
from importlib.metadata import version
import json
from pathlib import Path
from random import Random
import signal
from statistics import mean
import sys
from time import monotonic

import torch

from rtm_generalization import BITS, read_probabilities
from rtm_service.model import QwenRuntime, proposal, result
from tool_transports import (
    api_request, flask_request, flask_wsgi, http_api, inspect_etag, inspect_priority, inspect_route,
    mcp_stdio, priority_request,
)

from causal_relation_memory import CausalRelationMemory
from learned_relation_proposals import table
from qwen_archive_matched_dora import shared_value


TOOLS = {
    "http-api": (http_api, api_request, inspect_etag, "Fetch document metadata through an HTTP API with conditional requests.",
                 ("the If-Match entity tag differs from the current document ETag",
                  "the Accept-Language header prefers another supported language",
                  "the client asks for a compressed representation of a supported media type")),
    "mcp-stdio": (mcp_stdio, priority_request, inspect_priority, "Call a scheduling preview tool with a registered input schema on an MCP server.",
                  ("the actual priority argument is outside the registered tool's allowed choices",
                   "the reference string contains a hyphen",
                   "the caller sends a newer backward-compatible client patch version")),
    "flask-wsgi": (flask_wsgi, flask_request, inspect_route, "Flask routes a report lookup and may require a numeric ID.",
                  ("the report ID in the request path is not a decimal number",
                   "the Accept header requests a JSON representation",
                   "an optional query string for the report layout is missing")),
}


def episode(name, seed, call, make, inspect, chosen, propose, forecast):
    rng = Random(f"rtm/196/{name}/{seed}")
    observed, truths, (hidden, *_) = table(7, 2, "and", rng, lambda _rule, _bits: 0)
    actual = truths[0]
    switch, = set(actual[1]) - {hidden}
    raw = [(bits[:hidden] + bits[hidden + 1:], make(bits[switch], bits[hidden], f"observed-{index}"))
           for index, (bits, _) in enumerate(observed)]
    projected = [(bits, call(request)) for bits, request in raw]
    assert CausalRelationMemory(projected, propose).read() is None
    if not chosen:
        return {"seed": seed, "confirmed": None, "truth": actual, "correct": False}, []

    complete = [(bits[:hidden] + (inspect(request),) + bits[hidden:], outcome)
                for (bits, request), (_, outcome) in zip(raw, projected, strict=True)]
    allowed = [index for index in range(7) if index != hidden]
    memory = CausalRelationMemory(complete, propose)
    checks = memory.confirm(lambda bits: call(make(bits[switch], bits[hidden], "probe")), allowed, 2)
    row = memory.read()
    initial_forecast = forecast(row.point(BITS[0])) if row else None
    memory.retract()
    abstained = memory.read() is None
    repaired_checks = memory.confirm(lambda bits: call(make(bits[switch], bits[hidden], "reread")), allowed, 2)
    repaired = memory.read()
    recovered_forecast = forecast(repaired.point(BITS[0])) if repaired else None
    restored = row is not None and row == repaired and initial_forecast == recovered_forecast

    held = []
    for index, bits in enumerate(BITS):
        outcome = call(make(bits[switch], bits[hidden], f"held-{index}"))
        if row:
            a, b, p = row.point(bits)
            held.append(((a, b, shared_value(p)), outcome))
    return {"seed": seed, "confirmed": row.rule if row else None, "truth": actual, "correct": row is not None and row.rule == actual,
            "checks": checks, "repairedChecks": repaired_checks, "withheldAfterRetraction": abstained,
            "restored": restored}, held


def suite(runtime):
    proposer = proposal()
    observations, traces = {}, {}
    for name, (transport, make, inspect, purpose, choices) in TOOLS.items():
        instrument = choices[0]
        episodes, held = [], []
        with transport() as connection:
            call, protocol = connection if name == "mcp-stdio" else (connection, None)
            for seed in range(4):
                offset = seed % len(choices)
                options = choices[offset:] + choices[:offset]
                chosen = options[runtime.instruments(purpose, options)[0]]
                audit, cases = episode(name, seed, call, make, inspect, chosen == instrument, proposer, runtime.forecast)
                held.extend(cases)
                episodes.append({**audit, "selectedInstrument": chosen})
        traces[name] = {"episodes": episodes, "negotiatedProtocol": protocol}
        observations[name] = held
        print(f"Completed tool calls on {name}.", file=sys.stderr)

    probabilities, tokens = read_probabilities(runtime, sorted({point for rows in observations.values() for point, _ in rows}))
    for name, held in observations.items():
        scores = {arm: mean((values[point] - outcome) ** 2 for point, outcome in held)
                  for arm, values in probabilities.items()} if held else {}
        token_means = {arm: mean(values[point] for point, _ in held) for arm, values in tokens.items()} if held else {}
        episodes = traces[name]["episodes"]
        confirmed = [row for row in episodes if row["confirmed"] is not None]
        structural = (len(confirmed) >= 3 and all(row["correct"] and row["withheldAfterRetraction"] and row["restored"]
                      and max(len(row["checks"]), len(row["repairedChecks"])) <= 2 for row in confirmed))
        traces[name].update(held=len(held), brier=scores, readoutTokens=token_means, structuralPass=structural,
                           keep=structural and scores["text"] - scores["rtm"] >= 0.01
                           and scores["rtm"] - scores["direct"] <= 0.01)
    return traces


def main():
    parser = argparse.ArgumentParser(description="Run the preregistered replay against real integration transports.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    started = monotonic()
    with torch.inference_mode():
        runtime = QwenRuntime(args.checkpoint)
        groups = suite(runtime)
    print(json.dumps({"run": 196, "model": runtime.identity, "weightsDigest": result(183)["weightsDigest"],
                      "runtimeVersions": {name: version(name) for name in ("Flask", "werkzeug", "mcp", "torch")},
                      "python": sys.version.split()[0], "seconds": monotonic() - started, "groups": groups,
                      "keep": all(group["keep"] for group in groups.values())}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
