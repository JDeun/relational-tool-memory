"""Versioned route diagnostics and prospective two-call validation."""

import argparse
import csv
import json
from configparser import ConfigParser, DuplicateOptionError
from decimal import Decimal, Inexact, localcontext
from fractions import Fraction
from functools import lru_cache, partial
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean
from typing import Literal
from xml.etree.ElementTree import ParseError, fromstring

from pydantic import BaseModel, Field
from rtm_directional_transport_holdout import http_tool, mcp_tool, stdio
from rtm_learned_source_acquisition import seal
from rtm_source_reading_plan import confidence_interval

TOOLS = ("xml", "ini", "csv", "decimal")
ACTIONS = ("trace", "common", "common-peer", "lane-0", "lane-1", "lane-2", "lane-3")
METHODS = ("adaptive", "greedy", "fixed", "traceFirst")
CONTROLS = METHODS[1:]
GROUPS = {"linked": 21, "imperfect": 18, "unbound": 6}
ROUTE = "/v3/validate"
RUN = 528
HELD = "rtm/528/native-held"
WORLDS = 512


class Request(BaseModel):
    episode: int = Field(ge=0, lt=WORLDS)
    version: Literal[1, 2]
    action: Literal["validate", "anchor", "trace", "common", "common-peer", "lane-0", "lane-1", "lane-2", "lane-3"]
    profile: int = Field(ge=0, lt=4)
    sequence: int = Field(ge=0, lt=10000)


API = {"openapi": "3.1.0", "info": {"title": "Versioned validation and bounded diagnostics", "version": "1"},
       "paths": {ROUTE: {"post": {"requestBody": {"content": {"application/json": {"schema": Request.model_json_schema()}}}}}}}


def provider_reads(route, changed, common, bound):
    if bound:
        return common, common
    return (2, changed) if route % 2 else (changed, 2)


def circuit(route_true):
    """Known calibration masses. Test-world route and change remain latent."""
    for lane, changed, traced in product(range(4), range(2), range(4)):
        route_mass = route_true if lane == traced else (24 - route_true) // 3
        for readings in product((0, 1), repeat=5):
            weight = route_mass * (3 if readings[0] == changed else 1)
            for index, bit in enumerate(readings[1:]):
                weight *= (7 if bit == changed else 1) if index == lane else 4
            common, peer = provider_reads(lane, changed, readings[0], route_true != 6)
            yield (traced, common, peer, *readings[1:]), changed, weight


def partition(states, action):
    groups = {}
    for row in states:
        groups.setdefault(row[0][action], []).append(row)
    return groups


def mass(states):
    return sum(row[2] for row in states)


def likelihood(states):
    return Fraction(sum(weight for _, changed, weight in states if changed), mass(states))


def residual(states):
    probability = likelihood(states)
    return mass(states) * probability * (1 - probability)


def risk(states, action):
    return sum(residual(group) for group in partition(states, action).values())


def second(states, first):
    return min((action for action in range(len(ACTIONS)) if action != first), key=lambda x: (risk(states, x), x))


@lru_cache(maxsize=2)
def calibrated(bound):
    states = list(circuit(21 if bound else 6))
    groups = [partition(states, action) for action in range(len(ACTIONS))]
    greedy = min(range(len(groups)), key=lambda a: (risk(states, a), a))
    adaptive = min(range(len(groups)), key=lambda a: (sum(risk(branch, second(branch, a)) for branch in groups[a].values()), a))
    fixed, fixed_second = min(combinations(range(len(groups)), 2),
                              key=lambda pair: (sum(risk(branch, pair[1]) for branch in groups[pair[0]].values()), pair))
    plans = {method: (action, {value: next_action if next_action is not None else second(branch, action)
                               for value, branch in groups[action].items()})
             for method, action, next_action in zip(METHODS, (adaptive, greedy, fixed, 0), (None, None, fixed_second, None), strict=True)}
    tables = {(first, fv, other, ov): likelihood(final)
              for first, branches in enumerate(groups) for fv, branch in branches.items()
              for other in range(len(groups)) if other != first for ov, final in partition(branch, other).items()}
    return states, plans, tables


def preflight():
    states, plans, _ = calibrated(True)
    immediate = {name: float(Fraction(3, 4) * (residual(states) - risk(states, a)) / mass(states))
                 for a, name in enumerate(ACTIONS)}
    risks = {}
    for group, accuracy in GROUPS.items():
        bound = group != "unbound"
        _, plans_used, tables = calibrated(bound)
        targets = list(circuit(accuracy))
        expected = {}
        for method, (first, follow) in plans_used.items():
            loss = Fraction()
            for signals, changed, weight in targets:
                other = follow[signals[first]]
                probability = tables[first, signals[first], other, signals[other]]
                loss += weight * (probability - changed) ** 2
            expected[method] = Fraction(3, 4) * loss / mass(targets)
        risks[group] = expected
    assert immediate["trace"] == 0 and all(risks["linked"][arm] - risks["linked"]["adaptive"] >= Fraction(2, 100)
                                          for arm in ("greedy", "fixed"))
    mixture = {arm: (2 * risks["linked"][arm] + risks["imperfect"][arm] + risks["unbound"][arm]) / 4 for arm in METHODS}
    assert all(mixture[arm] - mixture["adaptive"] >= Fraction(1, 100) for arm in CONTROLS)
    mix = {arm: float(risk) for arm, risk in mixture.items()}
    linked = {name: {"first": ACTIONS[first], "follow": {str(k): ACTIONS[v] for k, v in follow.items()}}
              for name, (first, follow) in plans.items()}
    return {"immediateGain": immediate, "linkedActions": linked,
            "expectedBrier": {group: {k: float(v) for k, v in row.items()} for group, row in risks.items()},
            "mixedExpectedBrier": mix}


def draw_world(namespace, site, group, accuracy):
    rng = Random(f"{namespace}/{site}")
    lane, old, changed = rng.randrange(4), rng.randrange(2), rng.randrange(2)
    traced = rng.choices(range(4), weights=[accuracy if x == lane else (24 - accuracy) // 3 for x in range(4)])[0]
    common, peer = provider_reads(lane, changed, changed ^ int(rng.randrange(4) == 0), group != "unbound")
    diagnostics = (traced, common, peer,
                   *(changed ^ int(rng.randrange(8) == 0) if x == lane else rng.randrange(2) for x in range(4)))
    return group, old, changed, diagnostics


@lru_cache(maxsize=WORLDS)
def world(episode):
    group = "linked" if episode < 256 else "imperfect" if episode < 384 else "unbound"
    return draw_world(HELD, episode, group, GROUPS[group])


def validates(kind, strict, serial):
    """Run a benign or challenging request against a native validator."""
    try:
        if kind == "xml":
            suffix = "\x01" if strict else ""
            fromstring(f"<item>{serial}{suffix}</item>")
        elif kind == "ini":
            ConfigParser(strict=strict).read_string(f"[entry]\nx={serial}\nx=other\n")
        elif kind == "csv":
            list(csv.reader([f'{serial},"unfinished'], strict=strict))
        else:
            with localcontext() as context:
                context.traps[Inexact] = strict
                Decimal(f"{serial}.25").quantize(Decimal("0.1"))
    except (ParseError, DuplicateOptionError, csv.Error, Inexact):
        return 1
    return 0


def identity(request, outcome, namespace=HELD):
    return sha256(json.dumps([namespace, request, outcome], sort_keys=True).encode()).hexdigest()


def resolve_case(population, kind, namespace, *, episode, version, action, profile, sequence, route_epoch=None):
    group, old, changed, signals = population
    if action == "validate":
        strict = old ^ (profile & 1) ^ int(version == 2 and profile < 3 and changed)
    elif action in ("anchor", "trace"):
        strict = 0
    else:
        strict = signals[ACTIONS.index(action)] == 1
    result = {"rejected": validates(kind, bool(strict), sequence)}
    if action == "trace":
        result["readRoute"] = signals[0]
    if action == "anchor":
        result["routeBound"] = group != "unbound"
    if action in ("common", "common-peer"):
        result["available"] = signals[ACTIONS.index(action)] != 2
    if route_epoch is not None and action in ("anchor", "trace"):
        result["diagnosticEpoch"] = route_epoch
    query = {"episode": episode, "version": version, "action": action, "profile": profile, "sequence": sequence}
    return {**result, "receipt": identity(query, result, namespace), "sequence": sequence}


def resolve(*, episode, version, action, profile, sequence):
    return resolve_case(world(episode), TOOLS[episode % len(TOOLS)], HELD, episode=episode, version=version,
                        action=action, profile=profile, sequence=sequence)


def execute(call, episode, version, action, profile, sequence, *, namespace=HELD):
    query = {"episode": episode, "version": version, "action": action, "profile": profile, "sequence": sequence}
    response = call(query)
    assert response["sequence"] == sequence and type(response["rejected"]) is int and response["rejected"] in (0, 1)
    packet = {k: v for k, v in response.items() if k not in ("receipt", "sequence")}
    assert response["receipt"] == identity(query, packet, namespace)
    return response


def reading(receipt, action):
    if action == 0:
        return receipt["readRoute"]
    return receipt["rejected"] if receipt.get("available", True) else 2


def predictions(change, ancient):
    return [float((1 - change if earlier else change) if profile < 3 else earlier)
            for profile, earlier in enumerate(ancient)]


def default_transport(episode):
    return ("openapi", "mcp")[(episode // len(TOOLS)) % 2]


def default_strategy(anchor):
    _, plans, predictions_table = calibrated(anchor["routeBound"])
    return plans, predictions_table


def capture(calls, count=WORLDS, *, namespace=HELD, world_for=world, transport_for=default_transport,
            strategy_for=default_strategy, summarize_rows=None, correction_arm="adaptive",
            actions=ACTIONS, read_receipt=reading):
    rows = []
    contexts = []
    take = partial(execute, namespace=namespace)
    for episode in range(count):
        transport = transport_for(episode)
        call = calls[transport]
        ancient = [take(call, episode, 1, "validate", point, point) for point in range(4)]
        anchor = take(call, episode, 2, "anchor", 0, 4)
        assert anchor["rejected"] == 0 and type(anchor["routeBound"]) is bool
        plans, table = strategy_for(anchor)
        rows.append({"world": episode, "transport": transport, "tool": TOOLS[episode % 4],
                     "ancient": ancient, "anchor": anchor, "arms": {name: {"first": plan[0]} for name, plan in plans.items()}})
        contexts.append((call, plans, table))
    first_seal = seal(rows)

    for row, (call, plans, _) in zip(rows, contexts, strict=True):
        for index, (name, arm) in enumerate(row["arms"].items()):
            first = arm["first"]
            receipt = take(call, row["world"], 2, actions[first], 0, 10 + index)
            arm.update(firstReceipt=receipt, second=plans[name][1][read_receipt(receipt, first)])
    second_seal = seal(rows)

    for row, (call, _, table) in zip(rows, contexts, strict=True):
        earlier = [receipt["rejected"] for receipt in row["ancient"]]
        for index, arm in enumerate(row["arms"].values()):
            first, second_action = arm["first"], arm["second"]
            receipt = take(call, row["world"], 2, actions[second_action], 0, 20 + index)
            flag = table[first, read_receipt(arm["firstReceipt"], first), second_action, read_receipt(receipt, second_action)]
            arm.update(secondReceipt=receipt, forecast=predictions(flag, earlier))
    forecast_seal = seal(rows)

    for row, (call, _, table) in zip(rows, contexts, strict=True):
        episode = row["world"]
        row["held"] = [take(call, episode, 2, "validate", point, 100 + point) for point in range(4)]
        arm = row["arms"][correction_arm]
        first, next_action = arm["first"], arm["second"]
        first_observation = read_receipt(arm["firstReceipt"], first)
        correct = read_receipt(arm["secondReceipt"], next_action)
        alternative = min(key for key in table if key[:3] == (first, first_observation, next_action) and key[3] != correct)
        earlier = [receipt["rejected"] for receipt in row["ancient"]]
        false_flag = table[alternative]
        false_forecast = predictions(false_flag, earlier)
        replay = take(call, episode, 2, actions[next_action], 0, 200)
        assert read_receipt(replay, next_action) == correct and replay["receipt"] != arm["secondReceipt"]["receipt"]
        restored = table[first, first_observation, next_action, read_receipt(replay, next_action)]
        assert predictions(restored, earlier) == arm["forecast"]
        row.update(group=world_for(episode)[0], correction={"changed": false_forecast != arm["forecast"], "replay": replay})
    summarize_rows = summarize if summarize_rows is None else summarize_rows
    return {"run": RUN, "seal": {"initial": first_seal, "afterFirst": second_seal, "forecasts": forecast_seal},
            "preflight": preflight(), "summary": summarize_rows(rows), "rows": rows}


def summarize(rows):
    def errors(row, method):
        return mean((probability - receipt["rejected"])**2 for probability, receipt in
                    zip(row["arms"][method]["forecast"], row["held"], strict=True))

    groups = {"all": rows}
    for field in ("group", "transport", "tool"):
        for label in sorted({row[field] for row in rows}):
            groups[label] = [row for row in rows if row[field] == label]
    panels = {label: {method: mean(errors(row, method) for row in panel) for method in METHODS}
              for label, panel in groups.items()}
    unbound = groups.get("unbound", ())
    assert all((row["arms"]["adaptive"]["first"], row["arms"]["adaptive"]["second"], row["arms"]["adaptive"]["forecast"])
               == (row["arms"]["greedy"]["first"], row["arms"]["greedy"]["second"], row["arms"]["greedy"]["forecast"]) for row in unbound)
    improvements = {}
    for arm in CONTROLS:
        differences = [errors(row, arm) - errors(row, "adaptive") for row in rows]
        improvements[arm] = {"gain": mean(differences), "interval": confidence_interval(differences)}
    max_regression = max(metrics["adaptive"] - metrics["greedy"] for label, metrics in panels.items() if label != "all")
    accepted = all(value["gain"] >= .01 and value["interval"][0] > 0 for value in improvements.values()) and max_regression <= .005
    return {"panels": panels, "gain": improvements, "maximumRegression": max_regression,
            "accepted": accepted, "changedOnCorrection": sum(row["correction"]["changed"] for row in rows),
            "actualCallsPerWorld": 2 * len(METHODS) + 10, "verifiedUnboundFallback": len(unbound)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        stdio(resolve, structured=True, payload_model=Request)
    elif args.preflight:
        print(json.dumps(preflight(), sort_keys=True, indent=2))
    elif not args.release:
        parser.error("The evaluated release hash is required.")
    elif args.audit:
        def actual(payload):
            return resolve(**payload)

        archived = json.loads(args.audit.read_text())
        observed = capture(dict.fromkeys(("openapi", "mcp"), actual))
        assert archived == {**observed, "release": args.release}
        print(json.dumps({"auditedWorlds": len(archived["rows"]), "seals": archived["seal"]}, sort_keys=True))
    else:
        with (http_tool(resolve, published=API, endpoint=ROUTE, structured=True) as http,
              mcp_tool(__file__, structured=True) as mcp):
            results = capture({"openapi": http, "mcp": mcp})
        print(json.dumps({**results, "release": args.release}, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
