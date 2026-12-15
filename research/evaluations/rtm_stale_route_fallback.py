"""Replay a fresh measurement and a fixed challenge within the two-call budget."""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from fractions import Fraction
from statistics import mean

import rtm_diagnostic_route_revalidation as prior
import rtm_matched_route_revalidation as matched
import rtm_route_execution_witness as witness
import rtm_signed_route_transfer as signed
from rtm_learned_source_acquisition import seal
from rtm_service.adaptive_measurement import (
    ROUTE_CHALLENGES, accept_challenge, collect_adaptive_measurement, resolve_challenge,
)
from rtm_service.versioned_execution import request_identity, stage_signature_payload

RUN = 538
NAMESPACE = "rtm/538/fresh-stale-fallback"
COHORTS = {"linked": 256, "imperfect": 128, "unmarked": 128, "legacyAlias": 128, "marked": 256}
SITES = tuple(group for group, size in COHORTS.items() for _ in range(size))
TOOLS = signed.TOOLS
COMMON_STAGE = "fresh-common"
CONTROL = ("common", "lane-0")
SECOND = tuple(prior.ACTIONS.index(action) for action in CONTROL)


def resolve(transport, *, preview, attempt, binding):
    episode, action, sample, epoch = (preview[key] for key in ("episode", "op", "sample", "epoch"))
    site, family = divmod(episode, len(TOOLS))
    current, reported, confirmed, common, lanes, old, delta = signed.policy_site(NAMESPACE, site, SITES[site])
    marker = episode * 4 + sample
    if action == "validate":
        strict = old ^ (sample & 1) ^ int(epoch == 2 and sample < 3 and delta)
        outcome = signed.native(family, bool(strict), marker)
        stages = [("validation", outcome)]
    elif action == "witness":
        outcome = 0
        if current:
            proof = signed.native(family, confirmed, marker)
            stages = list(zip(signed.PROJECTIONS, (reported >> 1, reported & 1, 1, proof), strict=True))
        else:
            # The old route flags are metadata. Only the fresh common check invokes the tool.
            stages = list(zip(signed.PROJECTIONS, (reported >> 1, reported & 1, 0, int(confirmed)), strict=True))
            stages.append((COMMON_STAGE, signed.native(family, bool(common), marker)))
    else:
        outcome = 0
        value = common if action == "common" else lanes[ROUTE_CHALLENGES.index(action) - 1]
        stages = [("challenge", signed.native(family, bool(value), marker))]
    receipt = {"attempt": attempt, "policy_version": f"policy-{epoch}", "status": "completed", "outcome": outcome,
               "scope": f"native-{episode}", "request_sha256": request_identity(preview, {})}
    packet = {"receipt": receipt, "executed_steps": [name for name, _ in stages], "executed_transitions": signed.span(stages)}
    key = signed.signer(f"r538-{transport}")
    return {**packet, "signature": key.sign(stage_signature_payload(packet, binding)).hex()}


def fixed_probability(common, lane):
    _, table = witness.controls(True)
    first, second = SECOND
    return table[first, common, second, lane]


def adaptive(call, episode, public, *, fresh):
    name = "fresh" if fresh else "previous"
    root = signed.commitment(NAMESPACE, name, episode)
    ticket = signed.adaptive_plan(episode, public, root)
    spec = ticket["plan"]["adaptive_route"]
    if fresh:
        spec["stale_fallback"] = {"common": signed.projection(COMMON_STAGE), "channel": "common", "lane": 0}
    actions = []

    def read(action, point, binding):
        assert point == 0
        actions.append(action)
        return signed.read(call, signed.preview(episode, action), binding, len(actions))

    scope = f"native-{episode}"
    packet = collect_adaptive_measurement(ticket, scope=scope, read=read)
    assert packet["status"] == "completed" and len(actions) == 2
    pair, = packet["adaptive_readings"]
    first, challenge = pair["witness"], pair["challenge"]
    action, identity, digest, first_value = resolve_challenge(spec, root, first, 0, signed.VERSION, scope, public)
    assert actions == ["witness", action]
    observed = signed.stage_value(challenge, episode, action, "challenge")
    if first_value is not None:
        assert first_value[0] == "common" and action == "lane-0"
        probability = fixed_probability(first_value[1], observed)
        values = [first_value[1], observed]
    else:
        reliability = witness.conservative_reliability(True) if action != "common" else Fraction(3, 4)
        probability = reliability if observed else 1 - reliability
        values = [observed]
    result = {"witness": first, "challenge": challenge, "action": action, "values": values}
    return result, float(probability), (identity, digest)


def fixed(call, episode, public):
    root = signed.commitment(NAMESPACE, "fixed", episode)
    pair = []
    for index, action in enumerate(CONTROL):
        binding = root if index == 0 else signed.commitment(root, pair[0]["signature"], action)
        request = signed.preview(episode, action)
        reading = signed.read(call, request, binding, index)
        accept_challenge(reading, 0, signed.VERSION, f"native-{episode}", public, request_identity(request, {}), binding)
        pair.append(reading)
    values = [signed.stage_value(pkt, episode, action, "challenge") for pkt, action in zip(pair, CONTROL, strict=True)]
    return {"reads": pair, "values": values}, float(fixed_probability(*values))


def expected_stale_risk():
    rows = list(witness.circuit(9, aliases=False))
    common, lane = SECOND
    losses = [Fraction(), Fraction()]
    for signals, changed, weight in rows:
        first = signals[common]
        before = Fraction(3 if first else 1, 4)
        after = fixed_probability(first, signals[lane])
        losses[0] += weight * (before - changed) ** 2
        losses[1] += weight * (after - changed) ** 2
    return dict(zip(("previous", "fresh"), (float(Fraction(3, 4) * loss / prior.mass(rows)) for loss in losses), strict=True))


def summarize(blocks):
    panels = defaultdict(list)
    for i, rows in enumerate(blocks):
        panels[SITES[i]].append(rows)
        panels["all"].append(rows)
        if SITES[i] in ("linked", "imperfect"):
            panels["nominal"].append(rows)

    def loss(row, arm):
        truth = (packet["receipt"]["outcome"] for packet in row["outcomes"])
        return mean((p - y) ** 2 for p, y in zip(row["forecast"][arm], truth, strict=True))

    report = {}
    for group, sites in panels.items():
        brier = {arm: mean(loss(row, arm) for rows in sites for row in rows) for arm in ("fresh", "previous", "fixed")}
        effect = {}
        for control in ("previous", "fixed"):
            shifts = [mean(loss(row, control) - loss(row, "fresh") for row in site) for site in sites]
            effect[control] = {"gain": mean(shifts), "interval": prior.confidence_interval(shifts), "sites": len(sites)}
        report[group] = {"brier": brier, "freshOver": effect}
    return report


def evaluate(calls, release):
    blocks, replay_plans = [], []
    counts = dict.fromkeys(calls, 0)

    def invoke(transport, payload):
        counts[transport] += 1
        return calls[transport](payload)

    for site, group in enumerate(SITES):
        rows = []
        for family, tool in enumerate(TOOLS):
            episode = site * len(TOOLS) + family
            transport = ("openapi", "mcp")[(site + family) % 2]
            public = signed.signer(f"r538-{transport}").public_key().public_bytes_raw().hex()

            def call(payload):
                return invoke(transport, payload)

            old = [signed.observe_validation(call, episode, public, sample, 1) for sample in range(4)]
            legacy, legacy_p, _ = adaptive(call, episode, public, fresh=False)
            fresh, fresh_p, replay_plan = adaptive(call, episode, public, fresh=True)
            control, fixed_p = fixed(call, episode, public)
            replay_plans.append(replay_plan)
            if group == "marked":
                assert legacy["action"] == "common" and fresh["action"] == "lane-0"
                assert fresh["values"] == control["values"] and fresh_p == fixed_p
            else:
                assert fresh["action"] == legacy["action"] and fresh["values"] == legacy["values"] and fresh_p == legacy_p
            previous = [packet["receipt"]["outcome"] for packet in old]
            probabilities = {"fresh": fresh_p, "previous": legacy_p, "fixed": fixed_p}
            rows.append({"episode": episode, "family": tool, "transport": transport, "firstObservations": old,
                         "fresh": fresh, "previous": legacy, "fixed": control,
                         "forecast": {name: prior.predictions(p, previous) for name, p in probabilities.items()}})
        blocks.append(rows)
    initial = seal(blocks)
    for row, (identity, digest) in zip((row for rows in blocks for row in rows), replay_plans, strict=True):
        transport, episode = row["transport"], row["episode"]
        public = signed.signer(f"r538-{transport}").public_key().public_bytes_raw().hex()

        def call(payload):
            return invoke(transport, payload)

        row["outcomes"] = [signed.observe_validation(call, episode, public, sample, 2) for sample in range(4)]
        action = row["fresh"]["action"]
        replay = signed.read(call, signed.preview(episode, action), digest, 3)
        accept_challenge(replay, 0, signed.VERSION, f"native-{episode}", public, identity, digest)
        assert signed.stage_value(replay, episode, action, "challenge") == row["fresh"]["values"][-1]
        assert replay["receipt"]["attempt"] != row["fresh"]["challenge"]["receipt"]["attempt"]
        row["replay"] = replay
    assert initial == seal([[{k: v for k, v in row.items() if k not in ("outcomes", "replay")} for row in rows]
                            for rows in blocks])
    assert sum(counts.values()) == 15 * len(SITES) * len(TOOLS)
    return {"run": RUN, "release": release, "sites": len(SITES), "calls": counts, "forecastSeal": initial,
            "expectedStaleBrier": expected_stale_risk(), "summary": summarize(blocks), "blocks": blocks}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--audit")
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(expected_stale_risk(), sort_keys=True))
    elif args.stdio:
        prior.stdio(lambda **request: resolve("mcp", **request), structured=True, payload_model=signed.Request)
    elif args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as stream:
            expected = json.load(stream)
        calls = {name: lambda request, transport=name: resolve(transport, **request) for name in ("openapi", "mcp")}
        replayed = evaluate(calls, expected["release"])
        assert replayed == expected
        print(json.dumps({"sites": expected["sites"], "calls": expected["calls"], "forecastSeal": expected["forecastSeal"]}, sort_keys=True))
    else:
        if not args.release:
            parser.error("--evaluate requires --release")
        with matched.persistent_http_tool(publication=signed.API, provider=lambda **request: resolve("openapi", **request)) as http:
            with prior.mcp_tool(__file__, structured=True) as mcp:
                result = evaluate({"openapi": http, "mcp": mcp}, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as zipped:
            zipped.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
