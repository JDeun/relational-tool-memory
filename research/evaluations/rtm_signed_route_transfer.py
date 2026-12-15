"""Evaluate signed two-call acquisition on previously unused native validators."""

import argparse
import gzip
import json
import struct
from collections import defaultdict
from email import policy
from email.errors import MessageDefect
from email.parser import BytesParser
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from ipaddress import IPv4Network
from pathlib import Path
from random import Random
from statistics import mean
from typing import Literal
from urllib.parse import parse_qs

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, Field

import rtm_diagnostic_route_revalidation as prior
import rtm_matched_route_revalidation as matched
import rtm_route_execution_witness as earlier
from rtm_learned_source_acquisition import seal
from rtm_service.adaptive_measurement import (
    ADAPTIVE_STAGE_MEASUREMENT, ROUTE_CHALLENGES, accept_challenge, collect_adaptive_measurement, next_challenge,
)
from rtm_service.versioned_execution import (
    request_identity, stage_measurement_value, stage_receipt, stage_signature_payload, valid_execution_receipt,
    verify_stage_signatures,
)

RUN = 537
NAMESPACE = "rtm/537/signed-new-native"
DEVELOPMENT = "rtm/537/independent-development"
TOOLS = ("ipv4-network", "binary-field", "mail-header", "query-string")
COHORTS = {"linked": (384, 21, False, True), "imperfect": (256, 18, False, True),
           "unmarked": (256, 9, False, True), "legacyAlias": (256, 9, True, True),
           "marked": (128, 9, False, False)}
SITES = tuple(group for group, (size, *_settings) in COHORTS.items() for _ in range(size))
NOMINAL = ("linked", "imperfect")
VERSION = "policy-2"
PROJECTIONS = ("route-high", "route-low", "diagnostic-current", "route-confirmed")
CONTROL = ("common", "lane-0")


class Preview(BaseModel):
    episode: int = Field(ge=0, lt=len(SITES) * len(TOOLS))
    op: Literal["validate", "witness", "common", "lane-0", "lane-1", "lane-2", "lane-3"]
    sample: int = Field(ge=0, lt=4)
    epoch: Literal[1, 2]


class Request(BaseModel):
    preview: Preview
    attempt: str = Field(pattern="^[0-9a-f]{64}$")
    binding: str = Field(pattern="^[0-9a-f]{64}$")


API = {**prior.API, "paths": {prior.ROUTE: {"post": {"requestBody": {"content": {
    "application/json": {"schema": Request.model_json_schema()}}}}}}}


@lru_cache(maxsize=2)
def signer(transport):
    # Repeatable keys for these isolated fixture providers only.
    return Ed25519PrivateKey.from_private_bytes(sha256(f"{NAMESPACE}/{transport}".encode()).digest())


def commitment(*parts):
    return sha256("|".join(map(str, parts)).encode()).hexdigest()


@lru_cache(maxsize=len(SITES))
def policy_site(namespace, site, group):
    _, accuracy, aliases, current = COHORTS[group]
    rng = Random(f"{namespace}/{site}")
    route, old, delta = rng.randrange(4), rng.randrange(2), rng.randrange(2)
    reported = rng.choices(range(4), weights=[accuracy if lane == route else (24 - accuracy) // 3 for lane in range(4)])[0]
    choices, weights = zip(*earlier.masks(route, aliases), strict=True)
    marker = rng.choices(choices, weights=weights)[0]
    common = delta ^ int(rng.randrange(4) == 0)
    lanes = tuple(delta ^ int(rng.randrange(8) == 0) if index == route else rng.randrange(2) for index in range(4))
    return current, reported, bool(marker & (1 << reported)), common, lanes, old, delta


def native(family, strict, marker):
    """Use each actual validator's strict setting on an independently checked boundary case."""
    try:
        if family == 0:
            IPv4Network(f"192.0.2.{1 + marker % 254}/24", strict=strict)
        elif family == 1:
            struct.pack(">B" if strict else ">H", 256 + marker % 256)
        elif family == 2:
            BytesParser(policy=policy.default.clone(raise_on_defect=strict)).parsebytes(
                f"Subject: {marker}\ninvalid header\n\nbody".encode())
        else:
            parse_qs(f"item={marker}&orphan", strict_parsing=strict)
    except (ValueError, struct.error, MessageDefect):
        return 1
    return 0


def span(stages):
    before = 0
    results = []
    for name, after in stages:
        results.append([name, before, after])
        before = after
    return results


def resolve(transport, *, preview, attempt, binding):
    episode, action, sample, epoch = (preview[key] for key in ("episode", "op", "sample", "epoch"))
    site, family = divmod(episode, len(TOOLS))
    current, reported, witnessed, common, lanes, old, delta = policy_site(NAMESPACE, site, SITES[site])
    marker = episode * 4 + sample
    if action == "validate":
        strict = old ^ (sample & 1) ^ int(epoch == 2 and sample < 3 and delta)
        outcome = native(family, bool(strict), marker)
        stages = [("validation", outcome)]
    elif action == "witness":
        outcome = 0
        proof = native(family, witnessed, marker)
        stages = list(zip(PROJECTIONS, (reported >> 1, reported & 1, int(current), proof), strict=True))
    else:
        outcome = 0
        observed = common if action == "common" else lanes[ROUTE_CHALLENGES.index(action) - 1]
        stages = [("challenge", native(family, bool(observed), marker))]
    receipt = {"attempt": attempt, "policy_version": f"policy-{epoch}", "status": "completed", "outcome": outcome,
               "scope": f"native-{episode}", "request_sha256": request_identity(preview, {})}
    packet = {"receipt": receipt, "executed_steps": [name for name, _ in stages], "executed_transitions": span(stages)}
    return {**packet, "signature": signer(transport).sign(stage_signature_payload(packet, binding)).hex()}


def preview(episode, action, sample=0, epoch=2):
    return {"episode": episode, "op": action, "sample": sample, "epoch": epoch}


def read(call, request, binding, ordinal):
    attempt = commitment(NAMESPACE, request["episode"], request["op"], binding, ordinal)
    packet = call({"preview": request, "attempt": attempt, "binding": binding})
    assert packet["receipt"]["attempt"] == attempt
    return {**packet, "point": 0}


def observe_validation(call, episode, public, sample, epoch):
    request = preview(episode, "validate", sample, epoch)
    binding = commitment(NAMESPACE, "validation", episode, epoch, sample)
    packet = read(call, request, binding, sample)
    receipt = packet["receipt"]
    assert valid_execution_receipt(receipt) and receipt["scope"] == f"native-{episode}"
    assert receipt["request_sha256"] == request_identity(request, {}) and receipt["policy_version"] == f"policy-{epoch}"
    verify_stage_signatures([packet], binding, public)
    assert packet["executed_transitions"] == [["validation", 0, receipt["outcome"]]]
    return packet


def projection(name):
    return {"stage": name, "projection": "after"}


def adaptive_plan(episode, public, root):
    def identity(action):
        return request_identity(preview(episode, action), {})

    spec = {"route_bits": [projection(name) for name in PROJECTIONS[:2]], "current": projection(PROJECTIONS[2]),
            "witness": projection(PROJECTIONS[3]), "witness_requests": [identity("witness")],
            "challenge_requests": [[identity(action) for action in ROUTE_CHALLENGES]]}
    return {"revision": 1, "policy_version": VERSION,
            "plan": {"sample_format": ADAPTIVE_STAGE_MEASUREMENT, "point_count": 1, "instrument": "challenge",
                     "plan_sha256": root, "signing_public_key": public, "adaptive_route": spec}}


def stage_value(packet, episode, action, name):
    return stage_measurement_value(packet, 0, VERSION, scope=f"native-{episode}",
                                   request_sha256=request_identity(preview(episode, action), {}), settings=projection(name))


def acquire(call, episode, public):
    scope = f"native-{episode}"
    root = commitment(NAMESPACE, "adaptive", episode)
    ticket = adaptive_plan(episode, public, root)
    spec = ticket["plan"]["adaptive_route"]
    selected = []

    def adaptive_read(action, point, binding):
        selected.append(action)
        assert point == 0
        return read(call, preview(episode, action), binding, len(selected))

    packet = collect_adaptive_measurement(ticket, scope=scope, read=adaptive_read)
    assert packet["status"] == "completed" and len(selected) == 2 and selected[0] == "witness"
    pair, = packet["adaptive_readings"]
    witness, challenge = pair["witness"], pair["challenge"]
    chosen, _, _ = next_challenge(spec, root, witness, 0, VERSION, scope, public)
    assert chosen == selected[1]
    observed = stage_value(challenge, episode, chosen, "challenge")
    key = (*[stage_value(witness, episode, "witness", name) for name in PROJECTIONS[2:]], observed)
    fixed_root = commitment(NAMESPACE, "fixed", episode)
    fixed = []
    for index, action in enumerate(CONTROL):
        binding = fixed_root if not fixed else commitment(fixed_root, fixed[0]["signature"], action)
        reading = read(call, preview(episode, action), binding, index)
        accept_challenge(reading, 0, VERSION, scope, public, request_identity(preview(episode, action), {}), binding)
        fixed.append(reading)
    common_root = commitment(NAMESPACE, "witness-common", episode)
    common_witness = read(call, preview(episode, "witness"), common_root, 1)
    accept_challenge(common_witness, 0, VERSION, scope, public, request_identity(preview(episode, "witness"), {}), common_root)
    common_binding = commitment(common_root, common_witness["signature"], "common")
    always_common = read(call, preview(episode, "common"), common_binding, 2)
    accept_challenge(always_common, 0, VERSION, scope, public, request_identity(preview(episode, "common"), {}), common_binding)
    assert common_witness["executed_transitions"] == witness["executed_transitions"]
    values = [stage_value(row, episode, action, "challenge") for row, action in zip(fixed, CONTROL, strict=True)]
    _, table = earlier.controls(True)
    fixed_probability = table[prior.ACTIONS.index("common"), values[0], prior.ACTIONS.index("lane-0"), values[1]]
    route_probability = earlier.conservative_reliability(True) if chosen != "common" else Fraction(3, 4)
    direct = {"adaptive": float(route_probability if observed else 1 - route_probability), "fixed": float(fixed_probability),
              "alwaysCommon": .75 if stage_value(always_common, episode, "common", "challenge") else .25}
    evidence = {"selected": chosen, "adaptive": pair, "fixed": fixed, "alwaysCommon": [common_witness, always_common], "key": key}
    return evidence, direct


def score_oracle():
    """Best expected calibration on the same three facts under the declared mixture."""
    observed = defaultdict(int)
    positives = defaultdict(int)
    for size, accuracy, aliases, current in COHORTS.values():
        for signals, delta, weight in earlier.circuit(accuracy, aliases=aliases):
            traced, proof = divmod(signals[earlier.WITNESS], 2)
            action = prior.ACTIONS.index(f"lane-{traced}") if current and proof else earlier.COMMON
            key = (int(current), proof, signals[action])
            observed[key] += size * weight
            positives[key] += delta * size * weight
    probability = {key: Fraction(positives[key], count) for key, count in observed.items()}
    risk = sum(observed[key] * p * (1 - p) for key, p in probability.items()) / sum(observed.values())
    return {key: float(value) for key, value in probability.items()}, float(Fraction(3, 4) * risk)


def train(directory, *, device):
    import torch
    from rtm_signed_route_memory import fit

    torch.set_num_threads(4)
    cases = []
    for ordinal in range(8192):
        current, reported, witnessed, common, lanes, _, delta = policy_site(DEVELOPMENT, ordinal, SITES[ordinal % len(SITES)])
        cases.append(((int(current), int(witnessed), lanes[reported] if current and witnessed else common), delta))
    fit(directory, cases, device=device)


def summarize(blocks):
    panels = defaultdict(list)
    for site, rows in enumerate(blocks):
        panels[SITES[site]].append(rows)
        if SITES[site] in NOMINAL:
            panels["nominal"].append(rows)
        panels["all"].append(rows)

    def loss(row, arm):
        outcomes = [item["receipt"]["outcome"] for item in row["outcomes"]]
        return mean((p - y) ** 2 for p, y in zip(row["forecast"][arm], outcomes, strict=True))

    scores, gains = {}, {}
    for group, sites in panels.items():
        scores[group] = {arm: mean(loss(row, arm) for site in sites for row in site) for arm in sites[0][0]["forecast"]}
        pairs = (("adaptive", "fixed"), ("adaptive", "alwaysCommon"), ("relational", "empirical"),
                 ("qwenRelational", "empirical"), ("relational", "individual"))
        gains[group] = {}
        for candidate, control in pairs:
            differences = [mean(loss(row, control) - loss(row, candidate) for row in site) for site in sites]
            gains[group][f"{candidate}Over{control}"] = {"gain": mean(differences),
                                                        "interval": prior.confidence_interval(differences), "sites": len(sites)}
    nominal = gains["nominal"]
    nominal_pass = all(matched.minimum_gain(nominal[name]) for name in ("adaptiveOverfixed", "adaptiveOveralwaysCommon"))
    maximum_regression = max(scores[g]["adaptive"] - scores[g]["fixed"] for g in ("unmarked", "legacyAlias", "marked"))
    return {"brier": scores, "gains": gains, "nominalPass": nominal_pass, "maxStressRegression": maximum_regression,
            "planningAccepted": nominal_pass and maximum_regression <= .005,
            "memoryAccepted": matched.minimum_gain(gains["all"]["qwenRelationalOverempirical"])}


def evaluate(calls, weights, checkpoint, release):
    import torch
    from rtm_signed_route_memory import predictions, verify_correction

    torch.set_num_threads(4)
    memory, model, training = predictions(weights, checkpoint, threads=4)
    oracle, irreducible = score_oracle()
    memory["oracle"] = oracle
    blocks = []
    counts = dict.fromkeys(calls, 0)

    def transport_for(episode):
        site, family = divmod(episode, len(TOOLS))
        return ("openapi", "mcp")[(site + family) % 2]

    def invoke(transport, body):
        counts[transport] += 1
        return calls[transport](body)

    for site in range(len(SITES)):
        rows = []
        for family, tool in enumerate(TOOLS):
            episode = site * len(TOOLS) + family
            transport = transport_for(episode)
            public = signer(transport).public_key().public_bytes_raw().hex()

            def call(body):
                return invoke(transport, body)

            old = [observe_validation(call, episode, public, point, 1) for point in range(4)]
            evidence, direct = acquire(call, episode, public)
            key = tuple(evidence["key"])
            direct.update({name: table[key] for name, table in memory.items()})
            forecast = {name: prior.predictions(p, [row["receipt"]["outcome"] for row in old]) for name, p in direct.items()}
            rows.append({"episode": episode, "family": tool, "transport": transport,
                         "old": old, "evidence": evidence, "forecast": forecast})
        blocks.append(rows)
    forecast_commitment = seal(blocks)
    for rows in blocks:
        for row in rows:
            episode, transport = row["episode"], row["transport"]
            public = signer(transport).public_key().public_bytes_raw().hex()

            def call(body):
                return invoke(transport, body)

            row["outcomes"] = [observe_validation(call, episode, public, point, 2) for point in range(4)]
            root = commitment(NAMESPACE, "adaptive", episode)
            first = row["evidence"]["adaptive"]["witness"]
            spec = adaptive_plan(episode, public, root)["plan"]["adaptive_route"]
            action, identity, binding = next_challenge(spec, root, first, 0, VERSION, f"native-{episode}", public)
            replay = read(call, preview(episode, action), binding, 3)
            accept_challenge(replay, 0, VERSION, f"native-{episode}", public, identity, binding)
            assert replay["receipt"]["attempt"] != row["evidence"]["adaptive"]["challenge"]["receipt"]["attempt"]
            reread = stage_value(replay, episode, action, "challenge")
            row["correction"] = {"replay": replay, "changed": verify_correction(model, tuple(row["evidence"]["key"]), reread)}
    assert forecast_commitment == seal([[{k: v for k, v in row.items() if k not in ("outcomes", "correction")} for row in rows]
                                        for rows in blocks])
    evidence_commitment = seal([[{k: v for k, v in row.items() if k not in ("forecast", "correction")}
                                 for row in rows] for rows in blocks])
    assert sum(counts.values()) == 15 * len(SITES) * len(TOOLS)
    return {"run": RUN, "release": release, "independentSites": len(SITES), "training": training,
            "forecastSeal": forecast_commitment, "evidenceSeal": evidence_commitment, "calls": counts,
            "populationOracleBrier": irreducible, "summary": summarize(blocks), "blocks": blocks}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        prior.stdio(lambda **request: resolve("mcp", **request), structured=True, payload_model=Request)
    elif args.train:
        train(args.weights, device=args.device)
    else:
        import sys

        def http_provider(**request):
            return resolve("openapi", **request)

        with matched.persistent_http_tool(publication=API, provider=http_provider) as http, prior.mcp_tool(__file__, structured=True) as mcp:
            result = evaluate({"openapi": http, "mcp": mcp}, args.weights, args.checkpoint, args.release)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as zipped:
            zipped.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
