"""Prospective signed evaluation through independent deployed schema scopes."""

import argparse
import base64
import binascii
import bz2
import csv
import datetime
import decimal
import gzip
import ipaddress
import json
import lzma
import os
import struct
import sys
import tomllib
import zlib
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import token_hex
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl

import numpy as np
import rtm_active_approval_structure as experiment
import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
import rtm_learned_approval_support as support
import rtm_parser_paired_revision as paired
import rtm_product_revision_shadow as product
import rtm_route_local_forecast as local
import rtm_signed_stage_cause_diagnostic as signed
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_probe_conditions import condition
from rtm_query_memory_retest import SPLITS, paired_summary
from rtm_schema_release import API, serve
from rtm_staged_relation_prior import probability

from rtm_model.revision_evidence import digest, trace_values
from rtm_model.revision_memory import MINIMUM_CONFIDENCE, RevisionWeights
from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import canonical
from rtm_service.versioned_execution import ToolProtocolError, request_identity

RUN = 669
BEFORE, AFTER = "r669-parser-before", "r669-parser-after"
SOURCES = ("openapi", "mcp")
TOOLS = ("csv-quotation", "utf8-error-policy", "struct-frame-length", "zlib-stream")
FIELDS = {"openapi": ("document", "profile_code"), "mcp": ("selector", "index")}


def parse(tool, strict, malformed, sequence):
    marker = f"field-{sequence}"
    try:
        match TOOLS[tool - 3]:
            case "csv-quotation":
                list(csv.reader(['"' + marker + ('' if malformed else '"')], strict=strict))
            case "utf8-error-policy":
                data = marker.encode() + (b"\xff" if malformed else b"")
                data.decode("utf-8", errors="strict" if strict else "replace")
            case "struct-frame-length":
                data = struct.pack(">I", sequence) + (b"!" if malformed else b"")
                (struct.unpack if strict else struct.unpack_from)(">I", data)
            case "zlib-stream":
                data = zlib.compress(marker.encode())
                (zlib.decompress if strict else zlib.decompressobj().decompress)(data[:-2] if malformed else data)
    except (csv.Error, UnicodeDecodeError, struct.error, zlib.error):
        return 1
    return 0


FRESH_TOOLS = ("base32-case", "decimal-precision", "json-control-character", "xz-stream")
EXTENDED_TOOLS = ("ip-network-host-bits", "base64-alphabet", "query-missing-value", "bz2-trailer")
READOUT_TOOLS = ("hex-digit-separator", "date-invalid-day", "toml-control-character", "gzip-trailer")


def fresh_parse(tool, strict, malformed, sequence):
    marker = f"entry-{sequence}"
    try:
        match FRESH_TOOLS[tool - 3]:
            case "base32-case":
                data = base64.b32encode(marker.encode())
                base64.b32decode(data.lower() if malformed else data, casefold=not strict)
            case "decimal-precision":
                context = decimal.Context(prec=4, traps=[decimal.Inexact] if strict else [])
                context.create_decimal(f"{sequence % 10}.1234" if malformed else f"{sequence % 10}.123")
            case "json-control-character":
                json.loads(f'"{marker}{"\t" if malformed else ""}"', strict=strict)
            case "xz-stream":
                data = lzma.compress(marker.encode())
                (lzma.decompress if strict else lzma.LZMADecompressor().decompress)(data[:-8] if malformed else data)
    except (binascii.Error, decimal.Inexact, json.JSONDecodeError, lzma.LZMAError):
        return 1
    return 0


def extended_parse(tool, strict, malformed, sequence):
    marker = f"case-{sequence}"
    try:
        match EXTENDED_TOOLS[tool - 3]:
            case "ip-network-host-bits":
                address = f"192.0.{sequence % 256}.{1 if malformed else 0}/24"
                ipaddress.ip_network(address, strict=strict)
            case "base64-alphabet":
                encoded = base64.b64encode(marker.encode())
                base64.b64decode(encoded + (b"!" if malformed else b""), validate=strict)
            case "query-missing-value":
                parse_qsl(f"example={marker}" + ("&tag" if malformed else "&tag=value"), strict_parsing=strict)
            case "bz2-trailer":
                data = bz2.compress(marker.encode())
                (bz2.decompress if strict else bz2.BZ2Decompressor().decompress)(data[:-9] if malformed else data)
    except (ValueError, OSError, EOFError):
        return 1
    return 0


def readout_parse(tool, strict, malformed, sequence):
    marker = f"observation-{sequence}"
    try:
        match READOUT_TOOLS[tool - 3]:
            case "hex-digit-separator":
                tokens = [f"{byte:02x}" for byte in marker.encode()]
                encoded = (" " if malformed else "").join(tokens)
                (binascii.unhexlify if strict else bytes.fromhex)(encoded)
            case "date-invalid-day":
                day = 30 if malformed else 18
                if not strict:
                    day = min(day, 28)
                datetime.date.fromisoformat(f"{2021 + sequence % 3}-02-{day:02d}")
            case "toml-control-character":
                payload = f'label = "{marker}{chr(1) if malformed else ""}"'
                tomllib.loads(payload if strict else payload.replace(chr(1), r"\u0001"))
            case "gzip-trailer":
                data = gzip.compress(marker.encode(), mtime=0)
                (gzip.decompress if strict else zlib.decompressobj(wbits=31).decompress)(data[:-8] if malformed else data)
    except (ValueError, OSError, EOFError, zlib.error):
        return 1
    return 0


def instrument_parse(tool, strict, malformed, sequence):
    informative = tool in (4, 6) or sequence % 7 >= 3
    return readout_parse(tool, strict, malformed and informative, sequence)


@dataclass(frozen=True)
class Fixture:
    run: int
    tools: tuple
    fields: dict
    parser: Callable

    @property
    def before(self):
        return f"r{self.run}-parser-before"

    @property
    def after(self):
        return f"r{self.run}-parser-after"


FIXTURES = {RUN: Fixture(RUN, TOOLS, FIELDS, parse),
            674: Fixture(674, FRESH_TOOLS, {"openapi": ("job", "probe_id"), "mcp": ("operation", "case_index")},
                         fresh_parse),
            677: Fixture(677, EXTENDED_TOOLS, {"openapi": ("experiment", "branch"), "mcp": ("record", "choice")},
                         extended_parse),
            679: Fixture(679, READOUT_TOOLS, {"openapi": ("sample", "test_id"), "mcp": ("item", "mode_id")},
                         readout_parse),
            683: Fixture(683, READOUT_TOOLS, {"openapi": ("measurement", "slot"), "mcp": ("sample", "setting_id")},
                         instrument_parse),
            685: Fixture(685, EXTENDED_TOOLS, {"openapi": ("preview", "variant"), "mcp": ("dry_run", "option")},
                         extended_parse),
            689: Fixture(689, TOOLS, {"openapi": ("trial", "format_id"), "mcp": ("run", "profile_id")}, parse),
            693: Fixture(693, READOUT_TOOLS, {"openapi": ("attempt", "input_idx"), "mcp": ("state", "row_id")},
                         readout_parse),
            696: Fixture(696, EXTENDED_TOOLS, {"openapi": ("check", "variant"), "mcp": ("option", "profile")},
                         extended_parse),
            697: Fixture(697, EXTENDED_TOOLS, {"openapi": ("context", "format"), "mcp": ("input", "type_id")},
                         extended_parse),
            701: Fixture(701, TOOLS, {"openapi": ("query", "case_id"), "mcp": ("draft", "index")}, parse),
            702: Fixture(702, TOOLS, {"openapi": ("object", "choice"), "mcp": ("variant", "row")}, parse),
            705: Fixture(705, READOUT_TOOLS, {"openapi": ("request", "profile_no"), "mcp": ("preview", "value_id")},
                         readout_parse),
            706: Fixture(706, READOUT_TOOLS, {"openapi": ("test", "input_id"), "mcp": ("check", "field_id")},
                         readout_parse),
            711: Fixture(711, EXTENDED_TOOLS, {"openapi": ("entry", "check_id"), "mcp": ("index", "dialect_id")},
                         extended_parse),
            712: Fixture(712, EXTENDED_TOOLS, {"openapi": ("sample", "test_case"), "mcp": ("record", "entry_id")},
                         extended_parse),
            713: Fixture(713, EXTENDED_TOOLS, {"openapi": ("value", "field_id"), "mcp": ("parse", "item_id")},
                         extended_parse),
            714: Fixture(714, EXTENDED_TOOLS, {"openapi": ("trial", "step_id"), "mcp": ("input", "query_id")},
                         extended_parse),
            718: Fixture(718, TOOLS, {"openapi": ("field", "mapping_id"), "mcp": ("query", "action_id")}, parse),
            719: Fixture(719, TOOLS, {"openapi": ("data", "form_id"), "mcp": ("choice", "branch_id")}, parse),
            720: Fixture(720, TOOLS, {"openapi": ("sample", "task_id"), "mcp": ("item", "dialect")}, parse),
            721: Fixture(721, TOOLS, {"openapi": ("choice", "test_id"), "mcp": ("value", "select_id")}, parse),
            726: Fixture(726, READOUT_TOOLS, {"openapi": ("argument", "lookup_id"), "mcp": ("sample", "input_key")},
                         readout_parse),
            727: Fixture(727, READOUT_TOOLS, {"openapi": ("row", "value_key"), "mcp": ("field", "query_key")},
                         readout_parse),
            729: Fixture(729, EXTENDED_TOOLS, {"openapi": ("code", "case_id"), "mcp": ("test", "select_key")},
                         extended_parse),
            730: Fixture(730, EXTENDED_TOOLS, {"openapi": ("field", "source_code"), "mcp": ("job", "form_id")},
                         extended_parse),
            736: Fixture(736, TOOLS, {"openapi": ("payload", "input_key"), "mcp": ("candidate", "mode")}, parse),
            737: Fixture(737, TOOLS, {"openapi": ("example", "setting"), "mcp": ("params", "index")}, parse),
            741: Fixture(741, READOUT_TOOLS, {"openapi": ("subject", "code_id"), "mcp": ("run", "mode_key")},
                         readout_parse),
            742: Fixture(742, READOUT_TOOLS, {"openapi": ("form", "style"), "mcp": ("case", "selection")},
                         readout_parse),
            747: Fixture(747, EXTENDED_TOOLS, {"openapi": ("item", "variant_id"), "mcp": ("input", "profile_key")},
                         extended_parse),
            748: Fixture(748, EXTENDED_TOOLS, {"openapi": ("object", "style_id"), "mcp": ("case", "code_key")},
                         extended_parse),
            756: Fixture(756, TOOLS, {"openapi": ("field", "rule_id"), "mcp": ("arg", "mode_id")}, parse),
            757: Fixture(757, TOOLS, {"openapi": ("data", "version_id"), "mcp": ("request", "option_key")}, parse),
            772: Fixture(772, READOUT_TOOLS, {"openapi": ("sample", "rule_index"), "mcp": ("entry", "source_id")},
                         readout_parse),
            773: Fixture(773, READOUT_TOOLS, {"openapi": ("params", "dialect"), "mcp": ("case", "mode_id")},
                         readout_parse),
            780: Fixture(780, EXTENDED_TOOLS, {"openapi": ("entry", "check_id"), "mcp": ("sample", "option_id")},
                         extended_parse),
            781: Fixture(781, EXTENDED_TOOLS, {"openapi": ("args", "rule_key"), "mcp": ("data", "choice_id")},
                         extended_parse),
            795: Fixture(795, READOUT_TOOLS, {"openapi": ("record", "style_key"), "mcp": ("object", "probe_code")},
                         readout_parse),
            796: Fixture(796, READOUT_TOOLS, {"openapi": ("subject", "index_key"), "mcp": ("event", "policy_index")},
                         readout_parse)}
fixture = FIXTURES[RUN]


def select_fixture(run):
    global fixture
    fixture = FIXTURES[run]
    return fixture


def domain(split):
    return f"rtm/{fixture.run}/product-prospective/{split}"


def source_for(split, group):
    return SOURCES[(SPLITS.index(split) + group) % len(SOURCES)]


def scope_name(split, group):
    return f"r{fixture.run}-{split}-{source_for(split, group)}-{group}"


def point(source, profile):
    outer, inner = fixture.fields[source]
    return {"payload": {outer: {inner: profile}}, "context": {}}


def scope_manifest(split, group, weights_digest, *, reuse_prefix):
    source = source_for(split, group)
    outer, inner = fixture.fields[source]
    schema = product.object_field(outer, product.object_field(inner, product.PROFILE))
    return {"name": scope_name(split, group), "schema": schema, "points": [point(source, p) for p in range(4)],
            "compound": False, "bind_policy_version": True, "require_execution_receipts": True,
            "paired_revision": {"weights_sha256": weights_digest, "points": list(range(4)), "reuse_prefix": reuse_prefix,
                                "providers": {source: signed.signer(source, domain(split)).public_key().public_bytes_raw().hex()}}}


def excursion(namespace, group):
    rng = Random(f"{namespace}/excursion/{group}")
    start = rng.randint(12, 28)
    stop = start + rng.randint(10, 24)
    if fixture.run == 713:
        start = rng.choice((2, 38)) + rng.randint(0, 6)
        stop = start + rng.randint(5, 15)
    if fixture.run in (718, 720, 726, 729, 736, 741, 747, 756, 772, 780, 795):
        start = rng.randint(4, 36)
        stop = start + rng.randint(8, 20)
    alternate = (group // 4) * 4 + (group + rng.randrange(1, 4)) % 4
    if fixture.run == 720 or (fixture.run in (726, 729, 736, 741, 747, 756, 772, 780, 795) and rng.randrange(2)):
        alternate ^= 4
    return start, stop, alternate


def faulty_channel(split, group):
    # One of the two replicates of each original type changes only the observation channel.
    pick = Random(f"rtm/{fixture.run}/cause/{group}").randrange(len(SPLITS))
    return fixture.run in (736, 741, 747, 756, 772, 780, 795) and SPLITS.index(split) == pick


def provider(source, request, *, outcome_seal=None):
    scope, episode, epoch, target = (request[k] for k in ("scope", "episode", "epoch", "target"))
    split = scope.split("-")[1]
    namespace = domain(split)
    key = signed.signer(source, namespace)
    if epoch in ("before", "after"):
        if not 0 <= episode < paired.PER_NAMESPACE or target is not None or request["profiles"] != list(range(4)):
            raise ToolProtocolError("Invalid revision calibration request.")
        group = episode // paired.PER_SCOPE
        policy = paired.policy(episode, epoch, namespace)
    else:
        if not experiment.CALIBRATION_CASES <= episode < experiment.END:
            raise ToolProtocolError("Expected a separate held policy.")
        group = experiment.coordinates(episode)[0]
        policy = experiment.world(episode, namespace=namespace)
        if fixture.run in (696, 701, 705, 711, 713, 718, 720, 726, 729, 736, 741, 747, 756, 772, 780, 795):
            start, stop, alternate = excursion(namespace, group)
            actual_path = epoch in ("confirm", "degraded", "outcome")
            inspector_only = actual_path and faulty_channel(split, group)
            if not inspector_only and start <= experiment.coordinates(episode)[2] < stop:
                other = episode + (alternate - group) * experiment.HELD_PER_SCOPE
                changed = experiment.world(other, policy.gate, namespace=f"{namespace}/temporary/{group}")
                policy = replace(policy, parsers=changed.parsers)
        if target != policy.query or target in request["profiles"]:
            raise ToolProtocolError("A forecast witness cannot inspect the held result.")
    version = fixture.before if epoch == "before" else fixture.after
    if (scope != scope_name(split, group) or source != source_for(split, group) or request["version"] != version
            or request["lane"] not in (0, 1) or (epoch == "outcome") != (outcome_seal is not None)):
        raise ToolProtocolError("Unapproved scope, epoch, or outcome stage.")
    if fixture.run in (736, 737, 741, 742, 747, 748, 756, 757, 772, 773, 780, 781, 795, 796) and epoch in ("confirm", "repeat", "degraded"):
        expected_nonce = digest([namespace, scope, episode, "recheck", epoch])
        allowed = {expected_nonce}
        if fixture.run in (780, 781):
            choices = request["profiles"] or range(4)
            allowed = {digest([namespace, scope, episode, "recheck", epoch, p])
                       for p in choices if p in range(4) and p != target}
        if request["nonce"] not in allowed or len(request["profiles"]) > 1:
            raise ToolProtocolError("Recheck must bind a single profile and its own channel.")
    if epoch == "degraded":
        if fixture.run not in (741, 742, 747, 748, 756, 757, 772, 773, 780, 781, 795, 796):
            raise ToolProtocolError("No degraded channel in this fixture.")
        if request["profiles"] and Random(f"{namespace}/degraded/{episode}").random() < 0.05:
            masks = list(policy.parsers)
            masks[request["lane"]] ^= 1 << request["profiles"][0]
            policy = replace(policy, parsers=tuple(masks))
    if epoch == "outcome":
        return product.complete_outcome(request, policy, key, point(source, target), parse=fixture.parser, seal=outcome_seal)
    if (fixture.run == 685 and target is not None
            and (epoch not in ("context", "probe") or (epoch == "context" and request["profiles"]))):
        raise ToolProtocolError("Context cannot include diagnostic results.")
    if fixture.run == 685 and epoch == "probe":
        points = request["profiles"]
        if len(points) > 1 or any(p not in range(4) for p in points):
            raise ToolProtocolError("At most one non-target diagnostic is permitted.")
        if points and (request["lane"] != routes.resolve_route(policy, target)
                       or not condition(fixture.run, split, episode, points[0])[1]):
            request = request | {"profiles": []}
    if epoch == "survey":
        if request["profiles"]:
            raise ToolProtocolError("Survey observations are set by the approved tool.")
        profiles = [p for p in range(4) if not policy.gate & (1 << p)
                    and routes.resolve_route(policy, p) == request["lane"]]
        request = request | {"profiles": profiles}
    return product.stage_packet(source, request, policy, key, namespace, parse=fixture.parser)


@contextmanager
def witnesses(outcome_seal=None):
    arguments = ("--fixture", str(fixture.run))
    if outcome_seal is not None:
        arguments += ("--outcome-seal", outcome_seal)
    with (persistent_http_tool(publication=product.PUBLICATION, endpoint=product.PATH,
                               provider=partial(provider, "openapi", outcome_seal=outcome_seal)) as http,
          grouped.mcp_tool(__file__, arguments=arguments, structured=True) as mcp):
        yield {"openapi": http, "mcp": mcp}


def request_packets(call, scope, plan, episode, attempt, epoch, profiles, target):
    return [call({"request": {"scope": scope, "plan": plan, "episode": episode, "nonce": attempt,
                              "epoch": epoch, "version": fixture.before if epoch == "before" else fixture.after,
                              "lane": lane, "profiles": list(points), "target": target}})
            for lane, points in enumerate(profiles)]


def verified_pair(packets, meta, instance, attempt, version, target):
    scope, schema = meta["name"], meta["paired_revision"]
    key, = schema["providers"].values()
    first, second = (trace_values(packet, scope, meta["plan"], key, version, instance, attempt, lane, target)
                     for lane, packet in enumerate(packets))
    assert first[:2] == second[:2] and first[3] != second[3]
    return first[0], first[1], (first[2], second[2])


def calibration(meta, schema, call, execute, split, group):
    source = source_for(split, group)
    status, approval = execute.request("GET", f"{API}/{meta['name']}/revision-evidence-plan")
    assert status == 200 and approval["profiles"] == [request_identity(**item) for item in meta["points"]]
    meta["plan"], meta["source"] = approval["plan_sha256"], source
    for revision, version in enumerate((fixture.before, fixture.after)):
        change = product.event(meta, schema, f"epoch-{revision}", revision, version, "policy_epoch")
        assert product.post_event(execute, meta, change) == (201, {"revision": revision + 1, "replayed": False})
    events = []
    for ordinal in range(paired.PER_SCOPE):
        episode = group * paired.PER_SCOPE + ordinal
        name, attempt = meta["name"], f"pair-{ordinal}"
        instance = digest([domain(split), name, episode])
        phases = {epoch: request_packets(call, name, meta["plan"], episode, attempt, epoch, (range(4), range(4)), None)
                  for epoch in ("before", "after")}
        event = product.event(meta, schema, attempt, ordinal + 2, fixture.after, "record_revision_pair",
                              instance=instance, replaces=None, **phases)
        assert product.post_event(execute, meta, event) == (201, {"revision": ordinal + 3, "replayed": False})
        events.append(event)
    return events


def calibration_masks(meta, events, split, group):
    evidence = []
    for ordinal, event in enumerate(events):
        episode = group * paired.PER_SCOPE + ordinal
        assert event["event_id"] == f"pair-{ordinal}" and event["expected_revision"] == ordinal + 2
        assert event["instance"] == digest([domain(split), meta["name"], episode])
        reads = [verified_pair(event[phase], meta, event["instance"], event["event_id"], version, None)
                 for phase, version in (("before", fixture.before), ("after", fixture.after))]
        (old_gate, _, old), (new_gate, _, new) = reads
        assert old_gate == new_gate and all(mask == 15 for mask, _ in (*old, *new))
        evidence.append((old_gate, [seen for _, seen in old], [seen for _, seen in new]))
    return evidence


def end_only(evidence):
    return [local.direct([(gate, 15, after[route]) for gate, _, after in evidence]) for route in (0, 1)]


def control_scores(weights, posterior, reset, gate, route, target, states):
    learned, empirical, structural = weights.relations(posterior, gate, route, target, states)
    return {"inferredDirect": float(structural[1::2].sum()), "sameHistoryDirect": float(empirical[1::2].sum()),
            "resetDirect": probability(reset[route], (gate, *states[route]), target), "uniform": .5}, float(learned[1::2].sum())


def case_forecast(meta, schema, call, execute, split, episode):
    policy = experiment.world(episode, namespace=domain(split))
    name, target, plan = meta["name"], policy.query, meta["plan"]
    survey_attempt = digest([domain(split), name, "survey", episode])
    attempt = digest([domain(split), name, "held", episode])
    instance = digest([domain(split), name, episode])
    survey = request_packets(call, name, plan, episode, survey_attempt, "survey", ((), ()), target)
    gate, route, initial = verified_pair(survey, meta, instance, survey_attempt, fixture.after, target)
    assert gate & (1 << target)
    known = initial[route][0]
    probe = next((p for p in policy.choices if not known & (1 << p)), policy.choices[0])
    profiles = [[p for p in range(4) if known & (1 << p) or (lane == route and p == probe)]
                for lane, (known, _) in enumerate(initial)]
    current = request_packets(call, name, plan, episode, attempt, "current", profiles, target)
    query = {"attempt": attempt, "instance": instance, "source": meta["source"], "policy_version": fixture.after,
             "forecast": {**meta["points"][target], "schema_sha256": schema.digest}, "current": current}
    response = product.get_forecast(execute, meta, query)
    return {"episode": episode, "target": target, "probe": probe, "survey": survey, "query": query, "response": response}


def audit_forecast(row, meta, split, group, weights, posterior, reset):
    episode = row["episode"]
    name, target, survey, query, response = meta["name"], row["target"], row["survey"], row["query"], row["response"]
    instance = digest([domain(split), name, episode])
    attempt = digest([domain(split), name, "held", episode])
    policy = experiment.world(episode, namespace=domain(split))
    assert group == experiment.coordinates(episode)[0] and target == policy.query
    assert query == {"attempt": attempt, "instance": instance, "source": meta["source"], "policy_version": fixture.after,
                     "forecast": {**meta["points"][target], "schema_sha256": ToolSchema(meta["schema"]).digest},
                     "current": query["current"]}
    survey_attempt = digest([domain(split), name, "survey", episode])
    gate, route, initial = verified_pair(survey, meta, instance, survey_attempt, fixture.after, target)
    new_gate, new_route, states = verified_pair(query["current"], meta, instance, attempt, fixture.after, target)
    probe = next((p for p in policy.choices if not initial[route][0] & (1 << p)), policy.choices[0])
    assert (gate, route) == (new_gate, new_route) and gate & (1 << target) and probe == row["probe"]
    assert states[1 - route] == initial[1 - route] and states[route][0] == initial[route][0] | (1 << probe)
    assert states[route][1] & initial[route][0] == initial[route][1]
    controls, numeric = control_scores(weights, posterior, reset, gate, route, target, states)
    assert response["revision"] == 2 + paired.PER_SCOPE
    assert (response["attempt"], response["policy_version"]) == (attempt, fixture.after)
    if (posterior.amax(-1) < MINIMUM_CONFIDENCE).any():
        assert response["status"] == "abstained" and response["probabilities"] is None
        return controls | {"qwenJoint": .5}, None
    assert response["status"] == "predicted"
    scores = response["probabilities"]
    assert abs(scores["structural"] - controls["inferredDirect"]) < 1e-10
    assert abs(scores["reference"] - controls["sameHistoryDirect"]) < 1e-10
    assert 0 <= scores["learned"] <= 1
    return controls | {"qwenJoint": scores["learned"]}, abs(scores["learned"] - numeric)


def signed_outcome(call, meta, row):
    query = row["query"]
    packet, = request_packets(call, meta["name"], meta["plan"], row["episode"], query["attempt"],
                               "outcome", ((),), row["target"])
    return packet


def verified_outcome(meta, row, packet, seal, split):
    receipt = packet["receipt"]
    key = signed.signer(meta["source"], domain(split)).public_key()
    key.verify(bytes.fromhex(packet["signature"]), product.outcome_signature_payload(digest([meta["plan"], seal]), receipt))
    outcome = receipt["outcome"]
    assert type(outcome) is int and outcome in (0, 1)
    assert receipt == {"attempt": row["query"]["attempt"], "scope": meta["name"], "policy_version": fixture.after,
                       "request_sha256": request_identity(**meta["points"][row["target"]]), "status": "completed",
                       "outcome": outcome}
    return outcome


def forecast_scopes(args, workspace, weights, *, startup_timeout):
    manifest = workspace / "scopes.json"
    domains = [(split, group) for split in SPLITS for group in range(len(experiment.PANELS))]
    scopes = [scope_manifest(split, group, weights.digest, reuse_prefix=args.reuse_prefix) for split, group in domains]
    manifest.write_text(canonical({"scopes": scopes}))
    common = ["--schema-manifest", str(manifest), "--checkpoint", str(args.checkpoint),
              "--memory-weights", str(args.weights), "--revision-memory-weights", str(args.revision_weights)]
    common += [value for meta in scopes for value in ("--versioned-execution-scope", meta["name"])]
    viewer, executor = token_hex(24), token_hex(24)
    (workspace / "viewer").write_text(viewer)
    (workspace / "executor").write_text(executor)
    results = []
    with witnesses() as calls, serve(workspace, common, workspace / "evidence.sqlite", viewer, executor,
                                    startup_timeout=startup_timeout) as (_, _, execute):
        for (split, group), meta in zip(domains, scopes, strict=True):
            schema = ToolSchema(meta["schema"])
            call = calls[source_for(split, group)]
            events = calibration(meta, schema, call, execute, split, group)
            evidence = calibration_masks(meta, events, split, group)
            posterior, reset = weights.posterior(evidence), end_only(evidence)
            first = experiment.CALIBRATION_CASES + group * experiment.HELD_PER_SCOPE
            rows = []
            for episode in range(first, first + experiment.HELD_PER_SCOPE):
                row = case_forecast(meta, schema, call, execute, split, episode)
                row["scores"], row["readoutDelta"] = audit_forecast(row, meta, split, group, weights, posterior, reset)
                rows.append(row)
            results.append({"split": split, "group": group, "meta": meta, "events": events, "rows": rows})
            print(f"{meta['name']}: forecasts collected ({len(rows)})", file=sys.stderr, flush=True)
    return results


def prepare(args, weights, workspace, *, startup_timeout=120):
    for tool in range(3, 7):
        assert [fixture.parser(tool, strict, bad, 27) for strict in (False, True) for bad in (False, True)] == [0, 0, 0, 1]
    return {"run": fixture.run, "release": args.release, "bundleSha256": weights.digest,
            "adapterSha256": sha256(args.weights.read_bytes()).hexdigest(), "prefixReuse": args.reuse_prefix,
            "scopes": forecast_scopes(args, workspace, weights, startup_timeout=startup_timeout)}


def outcomes_for(scopes, seal):
    with witnesses(seal) as calls:
        return {scope["meta"]["name"]: [signed_outcome(calls[scope["meta"]["source"]], scope["meta"], row)
                                         for row in scope["rows"]] for scope in scopes}


def capture(args, weights):
    with TemporaryDirectory(prefix="rtm-product-prospective-") as directory:
        workspace = Path(directory)
        sealed = prepare(args, weights, workspace)
        with (workspace / "forecast-seal.json").open("x") as handle:
            handle.write(canonical(sealed))
            handle.flush()
            os.fsync(handle.fileno())
        seal = sha256((workspace / "forecast-seal.json").read_bytes()).hexdigest()
        print(f"forecast seal {seal}", file=sys.stderr, flush=True)
        outcomes = outcomes_for(sealed["scopes"], seal)
    return {"sealed": sealed, "seal": seal, "outcomes": outcomes}


def score(tape, weights):
    sealed, seal = tape["sealed"], tape["seal"]
    assert sealed["run"] == fixture.run and sealed["bundleSha256"] == weights.digest and digest(sealed) == seal
    per_split, losses, blocks, masks = {}, [], [], []
    assert len(sealed["scopes"]) == len(SPLITS) * len(experiment.PANELS)
    for split in SPLITS:
        scores, truth, blocks_rows, abstentions, deltas = [], [], [], 0, []
        entries = [entry for entry in sealed["scopes"] if entry["split"] == split]
        for group, entry in enumerate(entries):
            meta = entry["meta"]
            assert entry["group"] == group and meta["name"] == scope_name(split, group)
            expected_meta = scope_manifest(split, group, weights.digest, reuse_prefix=sealed["prefixReuse"])
            source = source_for(split, group)
            schema = ToolSchema(expected_meta["schema"])
            contract = expected_meta["paired_revision"]
            plan = digest(["rtm/paired-revision/1", meta["name"], schema.digest,
                           [request_identity(**p) for p in expected_meta["points"]], contract["providers"], weights.digest])
            assert meta == expected_meta | {"plan": plan, "source": source}
            assert len(entry["events"]) == paired.PER_SCOPE and len(entry["rows"]) == experiment.HELD_PER_SCOPE
            evidence = calibration_masks(meta, entry["events"], split, group)
            posterior, reset = weights.posterior(evidence), end_only(evidence)
            first = experiment.CALIBRATION_CASES + group * experiment.HELD_PER_SCOPE
            for episode, row, packet in zip(range(first, first + experiment.HELD_PER_SCOPE), entry["rows"],
                                            tape["outcomes"][meta["name"]], strict=True):
                assert episode == row["episode"]
                arm, delta = audit_forecast(row, meta, split, group, weights, posterior, reset)
                assert all(abs(value - row["scores"][name]) <= 1e-12 for name, value in arm.items())
                assert row["readoutDelta"] is None if delta is None else abs(delta - row["readoutDelta"]) <= 1e-12
                scores.append(row["scores"])
                abstentions += delta is None
                if delta is not None:
                    deltas.append(delta)
                truth.append(verified_outcome(meta, row, packet, seal, split))
                tool = fixture.tools[experiment.coordinates(row["episode"])[3] - 3]
                masks.append((experiment.PANELS[group].startswith("novel/"), tool))
                blocks_rows.append({"effective": {"request": {"scope_id": meta["name"]}}, "tool": tool})
        cases = len(experiment.PANELS) * experiment.HELD_PER_SCOPE
        assert len(scores) == cases
        loss = {name: (np.asarray([row[name] for row in scores]) - truth)**2 for name in scores[0]}
        losses.append(loss)
        blocks.append(support.block_draws(blocks_rows))
        per_split[split] = {"cases": cases, "abstained": abstentions, "maximumReadoutDelta": max(deltas, default=None),
                            "brier": {name: float(values.mean()) for name, values in loss.items()}}
    brier, gains, gates = paired_summary(losses, blocks, masks, per_split, run=fixture.run, tool_names=fixture.tools)
    gates["productCoverage"] = all(row["abstained"] == 0 for row in per_split.values())
    return {"run": fixture.run, "release": sealed["release"], "forecastSeal": seal, "bundleSha256": weights.digest,
            "gates": gates, "accepted": all(gates.values()), "brier": brier, "pairedGains": gains, "splits": per_split}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=int, choices=FIXTURES, default=RUN)
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--outcome-seal")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--revision-weights", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--reuse-prefix", action="store_true")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    select_fixture(args.fixture)
    if args.stdio:
        grouped.stdio(partial(provider, "mcp", outcome_seal=args.outcome_seal), name="Prospective parser witness",
                      structured=True, payload_model=product.Envelope)
    else:
        if args.revision_weights is None or (args.capture is None) == (args.audit is None):
            parser.error("Supply the revision weights and either a capture or an audit path")
        weights = RevisionWeights.load(args.revision_weights)
        if args.capture:
            if not all((args.checkpoint, args.weights, args.release)):
                parser.error("Capture requires the checkpoint, adapter weights, and release")
            tape = capture(args, weights)
            with args.capture.open("xb") as output, gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as archive:
                archive.write(canonical(tape).encode())
        else:
            with gzip.open(args.audit, "rt") as archive:
                tape = json.load(archive)
        print(json.dumps(score(tape, weights), sort_keys=True, indent=2))
