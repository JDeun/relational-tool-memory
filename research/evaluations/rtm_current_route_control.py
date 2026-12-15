"""Compare a current-route positive control with a repeated signed diagnosis."""

import argparse
import gzip
import json
import sys
from base64 import b64encode
from binascii import a2b_base64
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product
from random import Random
from statistics import mean
from typing import Literal
from urllib.parse import unquote

from pydantic import BaseModel, Field

import rtm_diagnostic_route_revalidation as prior
import rtm_matched_route_revalidation as matched
import rtm_route_recency_preflight as recency
from rtm_learned_source_acquisition import seal
from rtm_signed_route_transfer import commitment, projection, signer, span
from rtm_service.adaptive_measurement import accept_challenge
from rtm_service.versioned_execution import (
    ToolProtocolError, request_identity, stage_measurement_value, stage_signature_payload,
)

REGIMES = {"steadyRecent": Fraction(0), "silentChange": Fraction(1, 2)}
TOOLS = ("json-control-character", "base64-trailing-data", "percent-encoded-utf8", "idna-label-length")
METHODS = {"chronological": ("repeat", (0, 1, 2)), "repeat": ("repeat", (0, 1, 2, 3)),
           "control": ("control", (0, 1, 2, 3)), "currentOnly": ("control", (2, 3))}
CONTROL_RATE = (Fraction(1, 16), Fraction(15, 16))
TRAINING_STEADY = Fraction(3, 4)
CURRENT_VERSION = "policy-3"
BIT = tuple(product((0, 1), repeat=6))
HISTORIES = tuple(product((0, 1), repeat=4))


@dataclass(frozen=True)
class Trial:
    run: int
    namespace: str
    per_group: int
    all_tools_per_site: bool
    candidate: str

    @property
    def methods(self):
        if self.candidate == "selective":
            return {"repeat": METHODS["repeat"], "selective": ("selective", (0, 1, 2, 3))}
        return METHODS


POSITIVE = Trial(541, "rtm/541/route-positive-control-held", 1024, True, "control")
SELECTIVE = Trial(543, "rtm/543/first-witness-selected-diagnostic", 3072, False, "selective")


class Preview(BaseModel):
    episode: int = Field(ge=0, lt=len(REGIMES) * max(POSITIVE.per_group, SELECTIVE.per_group) * len(TOOLS))
    op: Literal["history", "repeat", "control", "selective", "lane", "common", "verify"]
    sample: int = Field(ge=0, lt=4)


class Request(BaseModel):
    preview: Preview
    attempt: str = Field(pattern="^[0-9a-f]{64}$")
    binding: str = Field(pattern="^[0-9a-f]{64}$")


API = {**prior.API, "paths": {prior.ROUTE: {"post": {"requestBody": {"content": {
    "application/json": {"schema": Request.model_json_schema()}}}}}}}


def key(history, proof, other):
    return sum(history[:2]), sum(history[2:]), proof, other


def view(observed, indices):
    return tuple(observed[i] for i in indices)


def extra_diagnostic(proof):
    return "control" if proof else "repeat"


def population(reset, extra, control_rate=CONTROL_RATE):
    p = recency.bit_mass
    for old, recent, current, hit, proof, other in BIT:
        state_weight = Fraction(1, 2) * p(old != recent, recency.SHIFT) * p(recent != current, reset)
        if not state_weight:
            continue
        proof_rate = recency.SENSITIVITY if hit else recency.FALSE_PROOF[current]
        selected = extra_diagnostic(proof) if extra == "selective" else extra
        extra_rate = control_rate[current] if selected == "control" else proof_rate
        state_weight *= p(hit, recency.HIT[current]) * p(proof, proof_rate) * p(other, extra_rate)
        for history in HISTORIES:
            weight = state_weight
            for bit, state in zip(history, (old, old, recent, recent), strict=True):
                weight *= p(bit, recency.HIT[state])
            yield key(history, proof, other), hit, weight


def calibrate(panels, indices):
    hits, weights = defaultdict(Fraction), defaultdict(Fraction)
    mixture = TRAINING_STEADY, 1 - TRAINING_STEADY
    for data, rate in zip(panels.values(), mixture, strict=True):
        for observed, hit, weight in data:
            selected = view(observed, indices)
            weights[selected] += weight * rate
            hits[selected] += hit * weight * rate
    return {selected: hits[selected] / weight for selected, weight in weights.items()}


def prediction(estimate):
    return recency.route_probability(estimate) if estimate > recency.POWER else Fraction(3, 4)


def brier_risk(data, table, indices):
    loss = Fraction()
    for observed, hit, weight in data:
        estimate = table[view(observed, indices)]
        actual = recency.route_probability(hit) if estimate > recency.POWER else Fraction(3, 4)
        loss += weight * (actual * (1 - actual) + (prediction(estimate) - actual) ** 2)
    return loss * Fraction(3, 4)


def expected_brier(data, table, indices):
    return float(brier_risk(data, table, indices))


def controls(trial=POSITIVE):
    populations = {kind: {name: tuple(population(reset, kind)) for name, reset in REGIMES.items()}
                   for kind in dict.fromkeys(kind for kind, _ in trial.methods.values())}
    tables = {}
    report = {name: {} for name in REGIMES}
    for method, (kind, indices) in trial.methods.items():
        panels = populations[kind]
        assert all(sum(row[-1] for row in panel) == 1 for panel in panels.values())
        tables[method] = calibrate(panels, indices)
        for name, panel in panels.items():
            report[name][method] = expected_brier(panel, tables[method], indices)
    return tables, report


def native(family, strict, marker):
    try:
        if family == 0:
            json.loads(f'"case-{marker}\x01"', strict=strict)
        elif family == 1:
            encoded = b64encode(f"{marker:08x}".encode())
            a2b_base64(encoded + b"\n", strict_mode=strict)
        elif family == 2:
            unquote(f"case-{marker}-%ED%A0%80", errors="strict" if strict else "replace")
        else:
            (f"{marker:08x}" + "a" * 56).encode("idna" if strict else "ascii")
    except ValueError:
        return 1
    return 0


@cache
def policy(site, trial):
    group, index = divmod(site, trial.per_group)
    name, reset = tuple(REGIMES.items())[group]
    rng = Random(f"{trial.namespace}/{name}/{index}")
    older = rng.randrange(2)
    recent = older ^ int(rng.random() < recency.SHIFT)
    current = recent ^ int(rng.random() < reset)
    history = tuple(rng.random() < recency.HIT[state] for state in (older, older, recent, recent))
    hit = rng.random() < recency.HIT[current]
    proof_rate = recency.SENSITIVITY if hit else recency.FALSE_PROOF[current]
    proof, repeated = (rng.random() < proof_rate for _ in range(2))
    positive = rng.random() < CONTROL_RATE[current]
    return history, hit, proof, repeated, positive, rng.randrange(2), rng.random()


def version(request):
    if request["op"] == "history":
        return f'policy-{1 + request["sample"] // 2}'
    return CURRENT_VERSION


def scope(episode):
    return f"recency-{episode}"


def provider_key(transport, trial=POSITIVE):
    return signer(f"r{trial.run}-{transport}")


def provider(transport, *, preview, attempt, binding, trial=POSITIVE):
    episode, op, sample = (preview[name] for name in ("episode", "op", "sample"))
    site, family = divmod(episode, len(TOOLS))
    history, hit, proof, repeated, positive, changed, noise = policy(site, trial)
    marker = episode * 8 + sample * 2
    if op == "history":
        stages = [("history", native(family, history[sample], marker))]
    elif op in ("repeat", "control", "selective"):
        proof = native(family, proof, marker)
        extra = extra_diagnostic(proof) if op == "selective" else op
        outcome = repeated if extra == "repeat" else positive
        stages = [("proof", proof), (extra, native(family, outcome, marker + 1))]
    elif op == "verify":
        stages = [("changed", native(family, changed, marker))]
    else:
        accuracy = recency.route_probability(hit) if op == "lane" else Fraction(3, 4)
        stages = [("diagnosis", native(family, changed ^ (noise >= accuracy), marker))]
    receipt = {"attempt": attempt, "policy_version": version(preview), "status": "completed", "outcome": 0,
               "scope": scope(episode), "request_sha256": request_identity(preview, {})}
    packet = {"receipt": receipt, "executed_steps": [name for name, _ in stages],
              "executed_transitions": span(stages)}
    signature = provider_key(transport, trial).sign(stage_signature_payload(packet, binding))
    return {**packet, "signature": signature.hex()}


def preview(episode, op, sample=0):
    return {"episode": episode, "op": op, "sample": sample}


def checked(packet, request, binding, public):
    return accept_challenge(packet, 0, version(request), scope(request["episode"]), public,
                            request_identity(request, {}), binding)


def read(call, request, binding, public, ordinal=0):
    attempt = commitment(POSITIVE.namespace, "attempt", binding, request_identity(request, {}), ordinal)
    packet = {**call({"preview": request, "binding": binding, "attempt": attempt}), "point": 0}
    assert checked(packet, request, binding, public)["attempt"] == attempt
    return packet


def value(packet, request, stage):
    return stage_measurement_value(packet, 0, version(request), scope=scope(request["episode"]),
                                   request_sha256=request_identity(request, {}), settings=projection(stage))


def first_evidence(witness, request, history):
    proof = value(witness, request, "proof")
    requested = request["op"]
    extra = extra_diagnostic(proof) if requested == "selective" else requested
    if witness["executed_steps"] != ["proof", extra]:
        raise ToolProtocolError("The signed stages do not match the approved diagnostic branch.")
    return key(history, proof, value(witness, request, extra))


def forecast(call, episode, public, tables, trial):
    root = commitment(trial.namespace, scope(episode), CURRENT_VERSION)
    records, bits = [], []
    for sample in range(4):
        request = preview(episode, "history", sample)
        prior_read = read(call, request, commitment(root, "history", sample), public)
        records.append(prior_read)
        bits.append(value(prior_read, request, "history"))
    history_root = commitment(root, *(record["signature"] for record in records))
    witnesses, evidence = {}, {}
    for kind in dict.fromkeys(kind for kind, _ in trial.methods.values()):
        request = preview(episode, kind)
        witness = read(call, request, commitment(history_root, kind), public)
        witnesses[kind] = witness
        evidence[kind] = first_evidence(witness, request, bits)
    forecasts, selected, challenges = {}, {}, {}
    for method, (kind, indices) in trial.methods.items():
        estimate = tables[method][view(evidence[kind], indices)]
        action = "lane" if estimate > recency.POWER else "common"
        request = preview(episode, action)
        binding = commitment(history_root, method, witnesses[kind]["signature"], request_identity(request, {}))
        packet = read(call, request, binding, public)
        probable = prediction(estimate)
        forecasts[method] = float(probable if value(packet, request, "diagnosis") else 1 - probable)
        selected[method], challenges[method] = action, packet
        if method == trial.candidate:
            replay = request, binding
    return {"history": records, "witnesses": witnesses, "challenges": challenges,
            "forecasts": forecasts, "selected": selected}, replay


def summary(blocks, trial):
    out = {}
    for index, name in enumerate(REGIMES):
        sites = blocks[index * trial.per_group:(index + 1) * trial.per_group]
        losses = [{method: mean(.75 * (row["forecasts"][method] - row["changed"]) ** 2 for row in site)
                   for method in trial.methods} for site in sites]
        paired = {}
        for method in trial.methods.keys() - {trial.candidate}:
            delta = [loss[method] - loss[trial.candidate] for loss in losses]
            paired[method] = {"gain": mean(delta), "interval": prior.confidence_interval(delta)}
        out[name] = {"sites": len(sites),
                     "brier": {method: mean(loss[method] for loss in losses) for method in trial.methods},
                     f"{trial.candidate}Over": paired}
    return out


def evaluate(connections, release, trial=POSITIVE):
    counts, native_counts = dict.fromkeys(connections, 0), dict.fromkeys(connections, 0)

    def invoke(transport, outgoing):
        counts[transport] += 1
        native_counts[transport] += 2 if outgoing["preview"]["op"] in ("repeat", "control", "selective") else 1
        return connections[transport](outgoing)

    tables, expected = controls(trial)
    blocks, replays = [], []
    for site in range(trial.per_group * len(REGIMES)):
        episodes = []
        families = range(len(TOOLS)) if trial.all_tools_per_site else ((site // 2) % len(TOOLS),)
        for family in families:
            tool = TOOLS[family]
            episode = site * len(TOOLS) + family
            transport = ("openapi", "mcp")[(site + family) % 2]
            public = provider_key(transport, trial).public_key().public_bytes_raw().hex()
            predicted, replay = forecast(lambda request: invoke(transport, request), episode, public, tables, trial)
            episodes.append({**predicted, "episode": episode, "tool": tool, "transport": transport})
            replays.append(replay)
        blocks.append(episodes)
    frozen = seal(blocks)
    for row, (request, binding) in zip((row for site in blocks for row in site), replays, strict=True):
        episode, transport = row["episode"], row["transport"]
        public = provider_key(transport, trial).public_key().public_bytes_raw().hex()

        def call(outgoing):
            return invoke(transport, outgoing)

        replay = read(call, request, binding, public, ordinal=1)
        prior_packet = row["challenges"][trial.candidate]
        assert prior_packet["receipt"]["attempt"] != replay["receipt"]["attempt"]
        assert value(prior_packet, request, "diagnosis") == value(replay, request, "diagnosis")
        verify = preview(episode, "verify")
        label = read(call, verify, commitment(trial.namespace, "label", frozen, episode), public)
        row.update(replay=replay, label=label, changed=value(label, verify, "changed"))
    assert frozen == seal([[{k: v for k, v in row.items() if k not in ("replay", "label", "changed")}
                            for row in site] for site in blocks])
    assert sum(counts.values()) == len(replays) * (8 + len(trial.methods))
    assert sum(native_counts.values()) == len(replays) * (10 + len(trial.methods))
    return {"run": trial.run, "release": release, "calls": counts, "nativeCalls": native_counts,
            "forecastSeal": frozen, "expectedBrier": expected, "summary": summary(blocks, trial), "blocks": blocks}


def contract(trial=POSITIVE):
    for family in range(len(TOOLS)):
        assert [native(family, False, 12), native(family, True, 12)] == [0, 1]
    key = provider_key("openapi", trial)
    public = key.public_key().public_bytes_raw().hex()
    request = preview(0, trial.candidate)
    binding = commitment(trial.namespace, "contract")
    valid = read(lambda outgoing: provider("openapi", trial=trial, **outgoing), request, binding, public)
    edited = deepcopy(valid)
    edited["executed_transitions"][-1][-1] ^= 1
    for packet, expected, digest in ((edited, request, binding), (valid, preview(1, "control"), binding),
                                     (valid, request, commitment(binding, "different-history")),
                                     (valid, preview(0, "repeat"), binding)):
        try:
            checked(packet, expected, digest, public)
        except ToolProtocolError:
            continue
        raise AssertionError("accepted a diagnostic with modified evidence or bindings")
    if trial.candidate == "selective":
        correct = first_evidence(valid, request, (0, 0, 0, 0))
        wrong_role = "repeat" if extra_diagnostic(correct[2]) == "control" else "control"
        wrong = deepcopy(valid)
        wrong["executed_steps"][-1] = wrong["executed_transitions"][-1][0] = wrong_role
        wrong["signature"] = key.sign(stage_signature_payload(wrong, binding)).hex()
        checked(wrong, request, binding, public)
        try:
            first_evidence(wrong, request, (0, 0, 0, 0))
        except ToolProtocolError:
            return
        raise AssertionError("accepted a validly signed but unauthorized diagnostic branch")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--audit")
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--release")
    parser.add_argument("--selective", action="store_true")
    args = parser.parse_args()
    trial = SELECTIVE if args.selective else POSITIVE
    if args.preflight:
        contract(trial)
        print(json.dumps(controls(trial)[1], sort_keys=True))
    elif args.stdio:
        prior.stdio(lambda **request: provider("mcp", trial=trial, **request), structured=True, payload_model=Request)
    elif args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as stream:
            archived = json.load(stream)
        assert archived["run"] == trial.run
        independent = {kind: lambda request, source=kind: provider(source, trial=trial, **request)
                       for kind in ("openapi", "mcp")}
        assert evaluate(independent, archived["release"], trial) == archived
        print(json.dumps({k: archived[k] for k in ("calls", "nativeCalls", "forecastSeal", "summary")}, sort_keys=True))
    else:
        if not args.release:
            parser.error("--evaluate requires --release")
        contract(trial)
        def resolve(**request):
            return provider("openapi", trial=trial, **request)

        arguments = ("--selective",) if args.selective else ()
        with matched.persistent_http_tool(publication=API, provider=resolve) as http:
            with prior.mcp_tool(__file__, arguments=arguments, structured=True) as mcp:
                report = evaluate({"openapi": http, "mcp": mcp}, args.release, trial)
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as compressed:
            encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
            for chunk in encoder.iterencode(report):
                compressed.write(chunk.encode())


if __name__ == "__main__":
    main()
