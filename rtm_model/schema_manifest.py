"""Load the operator-controlled schema and approved measurement grids."""

import json
from decimal import Decimal

from rtm_service.adaptive_measurement import ROUTE_CHALLENGES
from rtm_service.api import unique_fields
from rtm_service.memory import identifier, require, shape, text
from rtm_service.versioned_execution import valid_attempt, valid_stage_projection

from .axis_memory import AxisMemory
from .discovery import decimal_domain
from .qwen import PersistentRTM
from .revision_evidence import RevisionEvidence
from .revision_memory import PROFILES, RevisionWeights
from .schema_memory import SchemaRTM
from .schema_relation import RelationProjection, request_identity
from .tool_schema import ToolSchema


def diagnostic_identity(schema, point):
    shape(point, ("payload", "context"))
    require(isinstance(point["context"], dict), "Expected a diagnostic context object.")
    schema.measure(point["payload"], context=point["context"])
    return request_identity(point["payload"], point["context"])


def selective_route_catalog(settings, ordered, channels):
    shape(settings, ("history", "repeat", "control", "channel", "route_when"))
    history = settings["history"]
    require(isinstance(history, list) and len(history) == 4,
            "A selective diagnostic needs two ordered results from each of two periods.")
    projections = (*ordered, *history, settings["repeat"], settings["control"])
    require(all(valid_stage_projection(setting) and setting["projection"] == "after" for setting in projections)
            and len({setting["stage"] for setting in projections}) == len(projections),
            "Selective diagnostic roles must read distinct signed stage outputs.")
    require(isinstance(settings["channel"], str) and settings["channel"] in channels,
            "A selective diagnostic must name a registered stage channel.")
    table = settings["route_when"]
    require(isinstance(table, list) and len(table) <= 36 and all(
        isinstance(row, list) and len(row) == 4
        and all(type(value) is int and 0 <= value <= limit for value, limit in zip(row, (2, 2, 1, 1), strict=True))
        for row in table), "Route decisions must contain two period counts, a witness bit and a diagnostic bit.")
    require(len({tuple(row) for row in table}) == len(table), "Selective route decisions must be distinct.")
    return settings


def adaptive_catalog(schema, adaptive, identities, channels):
    selective = isinstance(adaptive, dict) and "selective" in adaptive
    mode = ("selective",) if selective else ("current",)
    if not selective and isinstance(adaptive, dict) and "stale_fallback" in adaptive:
        mode += ("stale_fallback",)
    if isinstance(adaptive, dict) and "require_same_policy_instance" in adaptive:
        mode += ("require_same_policy_instance",)
    shape(adaptive, ("route_bits", "witness", "challenge_points", *mode))
    bits = adaptive["route_bits"]
    require(isinstance(bits, list) and len(bits) == 2
            and all(map(valid_stage_projection, (*bits, adaptive["witness"]))),
            "Expected two ordered route bits and a witnessed stage projection.")
    points = adaptive["challenge_points"]
    require(isinstance(points, list) and len(points) == len(identities)
            and all(isinstance(row, list) and len(row) == len(ROUTE_CHALLENGES) for row in points),
            "Expected a common request and four route challenges at each point.")
    choices = [[diagnostic_identity(schema, point) for point in row] for row in points]
    all_identities = [*identities, *(identity for row in choices for identity in row)]
    require(len(set(all_identities)) == len(all_identities),
            "Adaptive witness and challenge requests must each have a distinct identity.")
    catalog = {"route_bits": bits, "witness": adaptive["witness"],
               "witness_requests": identities, "challenge_requests": choices}
    bind_instance = adaptive.get("require_same_policy_instance", False)
    require(type(bind_instance) is bool, "Expected a Boolean policy instance requirement.")
    if bind_instance:
        catalog["require_same_policy_instance"] = True
    if selective:
        catalog["selective"] = selective_route_catalog(adaptive["selective"], (*bits, adaptive["witness"]), channels)
    else:
        require(valid_stage_projection(adaptive["current"]), "Expected a current stage projection.")
        catalog["current"] = adaptive["current"]
    if "stale_fallback" in adaptive:
        fallback = adaptive["stale_fallback"]
        shape(fallback, ("common", "channel", "lane"))
        require(valid_stage_projection(fallback["common"]) and isinstance(fallback["channel"], str)
                and fallback["channel"] in channels and type(fallback["lane"]) is int
                and 0 <= fallback["lane"] < len(ROUTE_CHALLENGES) - 1,
                "A stale fallback requires a current stage projection, a registered channel and an approved lane.")
        catalog["stale_fallback"] = fallback
    return catalog


def instrument_catalog(value, decimal_keys=(), *, schema=None, point_count=None):
    core = ("purpose", "channels")
    optional = tuple(key for key in ("decimal_channels", "stage_diagnostics") if isinstance(value, dict) and key in value)
    shape(value, (*core, *optional))
    purpose = text(value["purpose"])
    channels = value["channels"]
    require(isinstance(channels, dict) and 2 <= len(channels) <= 8, "Expected 2 to 8 registered read-only instruments.")
    catalog = {"purpose": purpose, "channels": {identifier(name): text(description) for name, description in channels.items()}}
    if "decimal_channels" in value:
        declared = value["decimal_channels"]
        require(isinstance(declared, dict) and declared and declared.keys() <= channels.keys(),
                "Decimal instruments must name registered read-only channels.")
        domains = {decimal_domain(key) for key in decimal_keys}
        for settings in declared.values():
            shape(settings, ("unit", "places"))
            unit, places = settings["unit"], settings["places"]
            require(isinstance(unit, str) and type(places) is int and (unit, str(places)) in domains,
                    "Decimal instruments must share a declared request unit and precision.")
        catalog["decimal_channels"] = declared
    if "stage_diagnostics" in value:
        diagnostics = value["stage_diagnostics"]
        optional = tuple(key for key in ("atomic", "signing_public_key", "adaptive_route")
                         if isinstance(diagnostics, dict) and key in diagnostics)
        shape(diagnostics, ("points", "channels", *optional))
        stage_channels, points = diagnostics["channels"], diagnostics["points"]
        require(isinstance(stage_channels, dict) and stage_channels and stage_channels.keys() <= channels.keys()
                and not stage_channels.keys() & catalog.get("decimal_channels", {}).keys()
                and all(map(valid_stage_projection, stage_channels.values())),
                "Expected registered binary stage channels with an approved projection.")
        atomic = diagnostics.get("atomic", False)
        require(type(atomic) is bool and (not atomic or len(stage_channels) >= 2),
                "Atomic stage diagnostics require at least two registered stage channels.")
        if "signing_public_key" in diagnostics:
            require(valid_attempt(diagnostics["signing_public_key"]) and (atomic or len(stage_channels) == 1),
                    "A stage signing key requires a 32-byte public key and a single channel or atomic diagnostic.")
        require(schema is not None and isinstance(points, list) and len(points) == point_count,
                "Expected one approved diagnostic request per measurement point.")
        identities = [diagnostic_identity(schema, point) for point in points]
        require(len(set(identities)) == point_count, "Expected distinct diagnostic request identities.")
        catalog["stage_diagnostics"] = {"channels": stage_channels, "request_sha256": identities}
        if atomic:
            catalog["stage_diagnostics"]["atomic"] = True
        if "signing_public_key" in diagnostics:
            catalog["stage_diagnostics"]["signing_public_key"] = diagnostics["signing_public_key"]
        if "adaptive_route" in diagnostics:
            require(atomic and "signing_public_key" in diagnostics, "An adaptive route requires a signed atomic diagnostic.")
            catalog["stage_diagnostics"]["adaptive_route"] = adaptive_catalog(
                schema, diagnostics["adaptive_route"], identities, stage_channels)
    return catalog


def load_cases(manifest, checkpoint, memory_weights, *, threads=4, axis_memory_weights=None, revision_memory_weights=None):
    raw = manifest.read_bytes()
    document = json.loads(raw, object_pairs_hook=unique_fields)
    shape(document, ("scopes",))
    scopes = document["scopes"]
    require(isinstance(scopes, list) and 1 <= len(scopes) <= 128, "Expected between one and 128 schema scopes.")
    if any(isinstance(entry, dict) and "decimal_measurements" in entry for entry in scopes):
        exact = json.loads(raw, object_pairs_hook=unique_fields, parse_float=Decimal)["scopes"]
        scopes = [precise if isinstance(entry, dict) and "decimal_measurements" in entry else entry
                  for entry, precise in zip(scopes, exact, strict=True)]
    has_axis_memory = any(isinstance(entry, dict) and "learned_axis_memory_sha256" in entry for entry in scopes)
    require(has_axis_memory == (axis_memory_weights is not None),
            "Axis memory weights are required exactly when an approved scope declares their digest.")
    axis_memory = AxisMemory.load(axis_memory_weights) if has_axis_memory else None
    has_revision_memory = any(isinstance(entry, dict) and "paired_revision" in entry for entry in scopes)
    require(has_revision_memory == (revision_memory_weights is not None),
            "Revision weights are required exactly when an approved scope declares paired revision evidence.")
    revision_weights = RevisionWeights.load(revision_memory_weights) if has_revision_memory else None
    prepared = {}
    for entry in scopes:
        require(isinstance(entry, dict), "Expected a scope declaration.")
        fields = ("name", "schema", "points", "compound")
        optional = tuple(key for key in ("instrumentation", "categorical", "temporal_probe_points", "bounded_forecast",
                                         "allow_probe_paths", "confirm_instrument_roles",
                                         "decimal_measurements", "presence_paths", "optional_integer_paths", "text_length_paths",
                                         "relation_projection", "hypothesis_prior", "joint_hypothesis_readout", "adaptive_joint_probes",
                                         "require_complete_joint_grid", "three_role_joint_readout", "discover_request_condition",
                                         "prioritize_condition_contrasts", "compound_request_conditions",
                                         "bind_policy_version",
                                         "require_versioned_measurements", "require_execution_receipts", "require_correction_receipts", "failure_codes",
                                         "track_failure_transitions", "learned_memory_comparison", "learned_axis_memory_sha256",
                                         "paired_revision")
                         if key in entry)
        shape(entry, (*fields, *optional))
        name = identifier(entry["name"])
        require(name not in prepared, "Scope names must be unique.")
        require(type(entry["compound"]) is bool, "Expected a Boolean compound setting.")
        categorical = entry.get("categorical", False)
        require(type(categorical) is bool, "Expected a Boolean categorical setting.")
        bounded = entry.get("bounded_forecast", False)
        require(type(bounded) is bool, "Expected a Boolean bounded forecast setting.")
        probe_paths = entry.get("allow_probe_paths", False)
        require(type(probe_paths) is bool, "Expected a Boolean probe path setting.")
        bind_version = entry.get("bind_policy_version", False)
        require(type(bind_version) is bool, "Expected a Boolean policy version binding setting.")
        versioned_measurements = entry.get("require_versioned_measurements", False)
        require(type(versioned_measurements) is bool and (not versioned_measurements or (bind_version and "instrumentation" in entry)),
                "Versioned measurements require a policy-bound scope with registered instruments.")
        execution_receipts = entry.get("require_execution_receipts", False)
        require(type(execution_receipts) is bool and (not execution_receipts or bind_version),
                "Execution receipts require a policy-bound scope.")
        correction_receipts = entry.get("require_correction_receipts", False)
        require(type(correction_receipts) is bool and (not correction_receipts or execution_receipts),
                "Correction receipts require execution receipts.")
        failure_codes = entry.get("failure_codes")
        require("failure_codes" not in entry or isinstance(failure_codes, list), "Expected a list of approved failure codes.")
        decimal_groups = entry.get("decimal_measurements")
        require("decimal_measurements" not in entry or isinstance(decimal_groups, list),
                "Expected declared decimal measurement groups.")
        presence_paths = entry.get("presence_paths")
        require("presence_paths" not in entry or isinstance(presence_paths, list),
                "Expected declared presence measurement paths.")
        optional_integer_paths = entry.get("optional_integer_paths")
        require("optional_integer_paths" not in entry or isinstance(optional_integer_paths, list),
                "Expected declared optional integer measurement paths.")
        text_length_paths = entry.get("text_length_paths")
        require("text_length_paths" not in entry or isinstance(text_length_paths, list),
                "Expected declared text length measurement paths.")
        schema = ToolSchema(entry["schema"], categorical=categorical, decimal_groups=decimal_groups,
                            presence_paths=presence_paths, optional_integer_paths=optional_integer_paths,
                            text_length_paths=text_length_paths)
        require(isinstance(entry["points"], list) and 1 <= len(entry["points"]) <= 128,
                "Expected between one and 128 approved points per scope.")
        points = []
        for point in entry["points"]:
            shape(point, ("payload", "context"))
            require(isinstance(point["context"], dict), "Expected a context object.")
            measurements = schema.measure(point["payload"], context=point["context"])
            require(schema.decimal_keys <= measurements.keys(), "Every approved point must measure the declared decimals.")
            points.append(measurements)
        instruments = (instrument_catalog(entry["instrumentation"], schema.decimal_keys, schema=schema, point_count=len(points))
                       if "instrumentation" in entry else None)
        temporal = entry.get("temporal_probe_points")
        if "temporal_probe_points" in entry:
            require(isinstance(temporal, list), "Expected a temporal refinement point list.")
        failure_transitions = entry.get("track_failure_transitions", False)
        require(type(failure_transitions) is bool and
                (not failure_transitions or bool(temporal) and bool(failure_codes) and execution_receipts),
                "Failure transitions require temporal probes and a receipt-bound failure catalog.")
        projection = RelationProjection.load(entry["relation_projection"]) if "relation_projection" in entry else None
        prior = entry.get("hypothesis_prior")
        require(("relation_projection" in entry) == ("hypothesis_prior" in entry)
                and ("hypothesis_prior" not in entry or isinstance(prior, dict)),
                "Learned hypotheses require an approved relation projection and prior.")
        joint_readout = entry.get("joint_hypothesis_readout", False)
        require(type(joint_readout) is bool and (not joint_readout or prior is not None),
                "Joint hypothesis readout requires an approved relation prior.")
        use_axis_memory = "learned_axis_memory_sha256" in entry
        if use_axis_memory:
            require(entry.get("learned_memory_comparison") is True and
                    entry["learned_axis_memory_sha256"] == axis_memory.weights_digest,
                    "Axis memory requires an approved comparison and a matching weights digest.")
        identities = (tuple(request_identity(point["payload"], point["context"]) for point in entry["points"])
                      if prior is not None or execution_receipts else None)
        paired = None
        if "paired_revision" in entry:
            settings = entry["paired_revision"]
            require(isinstance(settings, dict), "Expected a paired revision declaration.")
            profiles = settings.get("points")
            require(execution_receipts and isinstance(profiles, list) and len(profiles) == PROFILES
                    and all(type(index) is int and 0 <= index < len(points) for index in profiles),
                    "Paired revision comparison requires execution receipts and four approved profiles.")
            paired = RevisionEvidence(name, schema.digest, [identities[index] for index in profiles], settings, revision_weights)
        prepared[name] = schema, points, entry["compound"], instruments, temporal, bounded, projection, prior, identities, {
            "bind_policy_version": bind_version, "require_versioned_measurements": versioned_measurements,
            "require_execution_receipts": execution_receipts, "require_correction_receipts": correction_receipts,
            "allow_probe_paths": probe_paths,
            "confirm_instrument_roles": entry.get("confirm_instrument_roles", False), "failure_codes": failure_codes,
            "track_failure_transitions": failure_transitions,
            "joint_hypothesis_readout": joint_readout,
            "adaptive_joint_probes": entry.get("adaptive_joint_probes", False),
            "require_complete_joint_grid": entry.get("require_complete_joint_grid", False),
            "three_role_joint_readout": entry.get("three_role_joint_readout", False),
            "discover_request_condition": entry.get("discover_request_condition", False),
            "prioritize_condition_contrasts": entry.get("prioritize_condition_contrasts", False),
            "compound_request_conditions": entry.get("compound_request_conditions", False),
            "condition_requests": entry["points"] if entry.get("discover_request_condition") is True else None,
            "learned_memory_comparison": entry.get("learned_memory_comparison", False),
            "axis_memory": axis_memory if use_axis_memory else None, "paired_revision": paired}
    joint_hypotheses = has_revision_memory or any(binding["joint_hypothesis_readout"] for *_, binding in prepared.values())
    reader = PersistentRTM.load(checkpoint, memory_weights, scope="schema-service", threads=threads, warmup=False,
                                joint_hypotheses=joint_hypotheses)
    return {name: (schema, SchemaRTM(reader, schema.digest, points, compound=compound, scope=name,
                                   instrumentation=instruments, temporal_probes=temporal, bounded_forecast=bounded,
                                   relation_projection=projection, hypothesis_prior=prior, request_identities=identities,
                                   **binding))
            for name, (schema, points, compound, instruments, temporal, bounded, projection, prior, identities, binding)
            in prepared.items()}
