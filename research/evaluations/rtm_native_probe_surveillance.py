"""Replay bounded surveillance through two physical native-reference policies."""

import argparse
from fractions import Fraction
from functools import cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

from pydantic import Field

import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
import rtm_paired_route_acquisition as trial
import rtm_richer_probe_controls as math_control
import rtm_signed_route_transfer as signed
import rtm_third_field_acquisition as third
from rtm_probe_change_monitor import wilson

RUN = 565
NAMESPACE = "rtm/565/native-reference-surveillance"
PANELS = ("familiar", "drift", "late224", "late448")
PANEL_SIZES = (16, 16, 32, 32)
SCOPES = tuple((panel, index) for panel, size in zip(PANELS, PANEL_SIZES, strict=True) for index in range(size))
METHODS = ("base", "extraIntervention")
SITE_LIMIT = 512
HORIZON, DEADLINE, STRIDE = math_control.TOTAL_CALLS, math_control.DEADLINE_CALLS, math_control.STRIDE_CALLS
STARTS = tuple(range(0, HORIZON, STRIDE))
take = partial(third.take, namespace=NAMESPACE)


class Probe(trial.Probe):
    episode: int = Field(ge=0, lt=len(SCOPES) * len(METHODS) * SITE_LIMIT)


API = {
    **trial.API,
    "info": {"title": "Native reference surveillance", "version": "1"},
    "paths": {third.ROUTE: {"post": {"requestBody": {"content": {"application/json": {
        "schema": Probe.model_json_schema(),
    }}}}}},
}


@cache
def planned_policies(scope, method):
    panel, replicate = SCOPES[scope]
    shift_after = {"late224": 224, "late448": 448}.get(panel)
    profiles = math_control.PROTOCOLS[METHODS[method]]
    cases, calls, changed_at = [], 0, None
    for site in range(SITE_LIMIT):
        if calls + 3 + len(profiles) > HORIZON:
            break
        if shift_after is not None and calls >= shift_after and changed_at is None:
            changed_at = calls
        rng = Random(f"{NAMESPACE}/{scope}/{site}")
        initial = tuple(rng.randrange(2) for _ in range(3))
        regime = 2 if changed_at is not None else int(panel != "familiar")
        prior = trial.law(initial, trial.RELIABILITY[regime], regime != 2)
        cases.append((initial, rng.choices(range(16), weights=prior, k=1)[0]))
        unequal = initial[1] != initial[2]
        calls += 3 + len(profiles) if unequal else 2
    assert cases and calls <= HORIZON
    return replicate % len(signed.TOOLS), tuple(cases), changed_at, calls


def provider(*, episode, first_option, second_option, malformed, sequence, compatibility_option=False):
    combined, site = divmod(episode, SITE_LIMIT)
    scope, method = divmod(combined, len(METHODS))
    kind, cases, _, _ = planned_policies(scope, method)
    initial, mask = cases[site]
    point = 4 * compatibility_option + 2 * first_option + second_option
    assert point < 7
    rejected = initial[point] if point < 3 else third.bit(mask, trial.PROFILES.index(point))
    outcome = signed.native(kind, bool(malformed and rejected), episode * 256 + sequence)
    receipt = sha256(f"{NAMESPACE}/{episode}/{point}/{int(malformed)}/{sequence}/{outcome}".encode()).hexdigest()
    return {"rejected": outcome, "receipt": receipt}


def likelihoods(positions):
    weak = math_control.marginal(trial.law((0, 1, 0), trial.RELIABILITY[1]), positions)
    null = math_control.marginal(trial.law((0, 1, 0), trial.RELIABILITY[2], False), positions)
    return tuple(Fraction(float(b)) / Fraction(float(a)) for a, b in zip(weak, null, strict=True))


def execute(call, scope, method):
    _, cases, switch, expected_calls = planned_policies(scope, method)
    profiles = math_control.PROTOCOLS[METHODS[method]]
    ratios = likelihoods(profiles)
    e_values = [Fraction(1)] * len(STARTS)
    observed, calls, alarm_at = [], 0, None
    for site in range(len(cases)):
        episode = (scope * len(METHODS) + method) * SITE_LIMIT + site
        initial = [take(call, episode, point, True, point) for point in (1, 2)]
        readings = []
        if initial[0]["rejected"] != initial[1]["rejected"]:
            initial.append(take(call, episode, 0, True, 0))
            left, right = trial.contrasts((initial[2]["rejected"], initial[0]["rejected"], initial[1]["rejected"]))
            order = (0, 1, 2, 3) if left > right else (1, 0, 2, 3)
            readings = [take(call, episode, trial.PROFILES[order[position]], True, 10 + offset)
                        for offset, position in enumerate(profiles)]
            category = sum(packet["rejected"] << offset for offset, packet in enumerate(readings))
            for index, starts_at in enumerate(STARTS):
                if starts_at <= calls:
                    e_values[index] *= ratios[category]
        calls += len(initial) + len(readings)
        observed.append({"episode": episode, "initial": initial, "readings": readings})
        if sum(e_values) >= 100 * len(STARTS):
            alarm_at = calls
            break
    assert calls <= HORIZON and (alarm_at is not None or calls == expected_calls)
    return {"physicalCalls": calls, "changedAt": switch, "alarmAt": alarm_at, "trace": observed}


def scores(records):
    results = {}
    for panel in PANELS:
        crowd = [row for row in records if row["panel"] == panel]
        results[panel] = {}
        for name in METHODS:
            methods = [row[name] for row in crowd]
            faults, hit, open_at_shift = 0, 0, 0
            for row in methods:
                shift, alarm = row["changedAt"], row["alarmAt"]
                if shift is None:
                    faults += alarm is not None
                elif alarm is not None and alarm <= shift:
                    faults += 1
                else:
                    open_at_shift += 1
                    hit += alarm is not None and alarm - shift <= DEADLINE
            results[panel][name] = {"scopes": len(methods), "earlyAlarms": faults, "openAtShift": open_at_shift,
                                    "detectionsWithinBudget": hit,
                                    "detectionRate": hit / open_at_shift if open_at_shift else None,
                                    "detectionInterval": wilson(hit, open_at_shift),
                                    "physicalCalls": sum(row["physicalCalls"] for row in methods)}
    candidate = "extraIntervention"
    passes = (all(results[label][candidate]["earlyAlarms"] <= 1 for label in PANELS[:2]) and
              all(results[label][candidate]["detectionRate"] >= .8 for label in PANELS[2:]))
    return results, passes


def evaluate(calls, release):
    records = []
    for scope, (panel, replicate) in enumerate(SCOPES):
        transport = ("openapi", "mcp")[(replicate // 4 + replicate) % 2]
        row = {"scope": scope, "panel": panel, "transport": transport}
        for arm, name in enumerate(METHODS):
            row[name] = execute(calls[transport], scope, arm)
        records.append(row)
    summary, passed = scores(records)
    return {"run": RUN, "release": release, "seal": grouped.seal(records), "summary": summary, "passed": passed,
            "scopes": records}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(provider, name="Native reference surveillance", structured=True, payload_model=Probe)
        return
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
            original = json.load(handle)
        result = evaluate(dict.fromkeys(("openapi", "mcp"), lambda request: provider(**request)), original["release"])
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"verifiedScopes": len(result["scopes"]), "seal": result["seal"]}, sort_keys=True))
        return
    with (persistent_http_tool(publication=API, provider=provider, endpoint=third.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = evaluate({"openapi": http, "mcp": mcp}, args.release)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
