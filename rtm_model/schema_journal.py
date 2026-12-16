"""SQLite-backed evidence transactions for named schema scopes."""

import hmac
import logging
import re
from copy import deepcopy
from hashlib import sha256
from secrets import token_bytes
from threading import RLock

from rtm_service.adaptive_measurement import (
    ADAPTIVE_STAGE_MEASUREMENT,
    accept_challenge,
    resolve_challenge,
    valid_adaptive_reading,
)
from rtm_service.ledger import ServiceError, canonical
from rtm_service.memory import identifier, require, shape, text
from rtm_service.versioned_execution import (
    STAGE_MEASUREMENT,
    ToolProtocolError,
    stage_measurement_value,
    valid_attempt,
    valid_execution_receipt,
    valid_measurement_reading,
    valid_stage_reading,
    valid_version,
    verify_stage_signatures,
)

from .revision_evidence import PAIR_EVENTS
from .schema_temporal import TemporalWorkflow, initial

EVENTS = {"observe": ("point", "rejected"), "probe": ("point", "rejected", "plan_sha256"),
          "correct": ("target", "rejected"), "retract": ("target",),
          "measure": ("instrument", "plan_sha256"), "unmeasure": ("instrument",),
          "temporal_result": ("point", "rejected", "plan_sha256"), "temporal_reset": (), "policy_epoch": (),
          "record_revision_pair": ("instance", "replaces", "before", "after"),
          "retract_revision_pair": ("instance", "replaces")}
EXECUTIONS = ("observe", "probe", "temporal_result")


def validate_event(event):
    require(isinstance(event, dict) and isinstance(event.get("type"), str) and event["type"] in EVENTS,
            "Unknown schema evidence event type.")
    measured = event["type"] == "temporal_result" and "measurements" in event
    versioned = event["type"] == "policy_epoch" or event["type"] in PAIR_EVENTS or "policy_version" in event
    batch = ()
    if event["type"] == "measure":
        batch = tuple(name for name in ("adaptive_readings", "stage_readings", "readings", "values") if name in event) or ("values",)
        require(len(batch) == 1, "Expected a single measurement format.")
    receipt = ("receipt",) if event["type"] in (*EXECUTIONS, "correct") and "receipt" in event else ()
    optional = (("measurements",) if measured else ()) + (("policy_version",) if versioned else ()) + batch + receipt
    shape(event, ("event_id", "expected_revision", "type", "schema_sha256", "source", *EVENTS[event["type"]], *optional))
    identifier(event["event_id"])
    text(event["source"])
    require(type(event["expected_revision"]) is int and 0 <= event["expected_revision"] < 2**63 - 1,
            "Invalid expected revision.")
    if versioned:
        require(valid_version(event["policy_version"]), "Expected an opaque tool policy version.")
    if event["type"] in PAIR_EVENTS:
        require(valid_attempt(event["instance"]), "Expected a signed policy instance ID.")
        if event["replaces"] is not None:
            identifier(event["replaces"])
    if receipt:
        require(valid_execution_receipt(event["receipt"]), "Expected a completed provider execution receipt.")
    if "target" in event:
        identifier(event["target"])
    if "point" in event:
        require(type(event["point"]) is int and event["point"] >= 0, "Invalid approved point.")
    if "rejected" in event:
        require(type(event["rejected"]) is int and event["rejected"] in (0, 1), "Expected an observed binary outcome.")
    if "instrument" in event:
        identifier(event["instrument"])
    if event["type"] in ("measure", "temporal_result"):
        require(isinstance(event["plan_sha256"], str) and re.fullmatch("[a-f0-9]{64}", event["plan_sha256"]),
                "Expected a SHA-256 plan identifier.")
    if "readings" in event:
        readings = event["readings"]
        require(isinstance(readings, list) and 1 <= len(readings) <= 128
                and all(valid_measurement_reading(reading, index) for index, reading in enumerate(readings)),
                "Expected ordered versioned readings with safe integer measurements.")
    if "stage_readings" in event:
        readings = event["stage_readings"]
        require(isinstance(readings, list) and 1 <= len(readings) <= 128
                and all(valid_stage_reading(reading, index) for index, reading in enumerate(readings)),
                "Expected ordered diagnostic receipts with completed stage transitions.")
    if "adaptive_readings" in event:
        readings = event["adaptive_readings"]
        require(isinstance(readings, list) and 1 <= len(readings) <= 128
                and all(valid_adaptive_reading(reading, index) for index, reading in enumerate(readings)),
                "Expected an ordered pair of signed diagnostics at each point.")
    if measured:
        values = event["measurements"]
        require(isinstance(values, dict) and len(values) <= 8, "Expected read-only measurements at probe time.")
        for name, value in values.items():
            identifier(name)
            require(type(value) is int and abs(value) <= 2**53 - 1, "Expected an integer instrument measurement.")
    return event


def planned(name, state, revision, check):
    if check is None:
        return None
    plan = {"anchor": check.anchor, "point": check.point, "schema_sha256": state["schema_sha256"]}
    if not check.discriminating:
        plan["discriminating"] = False
    if check.confirmation:
        plan["confirm_instruments"] = list(check.confirmation)
    if check.joint_hypothesis:
        plan["joint_hypothesis_probe"] = True
    if check.independent_of_sources:
        plan["independent_of_sources"] = list(check.independent_of_sources)
    binding = canonical([name, revision, state["grid_sha256"], state["weights_sha256"], plan])
    return {**plan, "plan_sha256": sha256(binding.encode()).hexdigest()}


def temporal_plan(workflow, revision):
    step = workflow.plan()
    if step is None:
        return None
    memory = workflow.memory
    epoch = workflow.state["epoch"]
    plan = {**step, "schema_sha256": memory.schema_digest, "epoch": epoch}
    binding = canonical(["rtm/temporal-step/1", memory.scope, memory.grid_digest, memory.reader.weights_digest,
                         revision, plan])
    return {**plan, "plan_sha256": sha256(binding.encode()).hexdigest()}


def initial_snapshot(memory):
    snapshot = memory.snapshot()
    if memory.temporal_probes is not None:
        snapshot["temporal"] = initial()
    if memory.bind_policy_version:
        snapshot["policy_versions"] = []
    if memory.paired_revision is not None:
        snapshot["revision_pairs"] = {}
    return snapshot


def may_forecast(temporal, policy, requested):
    return (not policy or (requested is not None and requested == policy["policy_version"])) and (
        temporal is None or temporal.active())


class SchemaJournal:
    def __init__(self, ledger, cases, *, create=True):
        self.ledger = ledger
        self.templates = {name: memory for name, (_schema, memory) in cases.items()}
        self._cache = {}
        self._measurement_key = token_bytes(32)
        self._lock = RLock()
        snapshots = {}
        for name, memory in self.templates.items():
            if memory.scope != name:
                raise ValueError("Durable scope must match the registered memory name.")
            snapshots[name] = initial_snapshot(memory)
        if create:
            self.ledger.create_snapshots(snapshots)
        elif any(self.ledger.initial(name) != snapshot for name, snapshot in snapshots.items()):
            raise ValueError("The audited case does not match its initial binding.")

    def prewarm(self):
        readers = {id(memory.reader): memory.reader for memory in self.templates.values()}
        projected = {id(memory.reader) for memory in self.templates.values()
                     if memory.hypothesis_slots is not None or memory.paired_revision is not None}
        revision_prefixes = {id(memory.reader) for memory in self.templates.values()
                             if memory.paired_revision is not None and memory.paired_revision.reuse_prefix}
        for identity, reader in readers.items():
            source = reader.prepare_schema_outcomes(self.ledger)
            logging.getLogger("uvicorn.error").info("Schema decoder calibration: %s", source)
            if identity in projected:
                source = reader.prepare_hypothesis_outcomes(self.ledger)
                logging.getLogger("uvicorn.error").info("Hypothesis decoder calibration: %s", source)
            if identity in revision_prefixes:
                reader.prepare_revision_prefixes()
        for memory in self.templates.values():
            memory.clear_hypothesis_decoder_cache()
            memory.prewarm()

    @staticmethod
    def _prepared_view(revision, state, memory):
        temporal = TemporalWorkflow(state["temporal"], memory) if "temporal" in state else None
        versions = state["policy_versions"] if memory.bind_policy_version else None
        policy = {} if versions is None else {"policy_version": versions[-1] if versions else None}
        return revision, memory, temporal, policy

    def _remember_view(self, name, view):
        with self._lock:
            cached = self._cache.get(name)
            if cached is None or cached[0] < view[0]:
                self._cache[name] = view

    def _view(self, name):
        with self._lock:
            previous = self._cache.get(name)
        known_revision = None if previous is None else previous[0]
        revision, state = self.ledger.get(name, known_revision=known_revision)
        if previous is not None and revision == known_revision:
            return previous
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None and cached[0] == revision:
                return cached
            view = self._prepared_view(revision, state, self.templates[name].replay(state))
            self._remember_view(name, view)
            return view

    def model_at(self, name):
        revision, memory, _, _ = self._view(name)
        return revision, memory

    def _structural_forecast(self, name, revision, memory, point, instruments):
        if memory.require_complete_joint_grid:
            return memory.forecast_measurement(point, instruments,
                                               read_sources=lambda ids: self.ledger.receipt_sources(name, revision, ids))
        return memory.forecast_measurement(point, instruments)

    def forecast(self, name, point, instruments=None, *, policy_version=None):
        revision, memory, temporal, policy = self._view(name)
        if not may_forecast(temporal, policy, policy_version):
            return revision, None
        _, probability = self._structural_forecast(name, revision, memory, point, instruments)
        return revision, probability

    def execution_outcome(self, name, point, policy_version):
        revision, memory, temporal, policy = self._view(name)
        if memory.failure_codes is None:
            raise ServiceError(404, "execution_outcomes_unavailable", "This scope has no approved failure catalog.")
        if not 0 <= point < memory.point_count:
            raise ServiceError(422, "invalid_evidence", "Unknown approved point.")
        value = memory.execution_outcome(point) if may_forecast(temporal, policy, policy_version) else None
        return {"revision": revision, "status": "observed", **value} if value is not None else {
            "revision": revision, "status": "abstained"}

    def hypothesis_forecast(self, name, point, instruments, identity, *, policy_version=None):
        revision, memory, temporal, policy = self._view(name)
        if memory.hypothesis_slots is None:
            raise ServiceError(404, "hypothesis_projection_unavailable", "This scope has no approved hypothesis prior.")
        if not may_forecast(temporal, policy, policy_version):
            return revision, None
        result = memory.hypothesis_forecast(
            point, instruments, identity, lambda ids: self.ledger.receipt_sources(name, revision, ids))
        return revision, result

    def paired_forecast(self, name, point, instruments, identity, *, fallback_only=False, policy_version=None):
        revision, memory, temporal, policy = self._view(name)
        if not may_forecast(temporal, policy, policy_version):
            return revision, None, None
        _, reference = self._structural_forecast(name, revision, memory, point, instruments)
        if fallback_only and reference is not None:
            return revision, {"status": "structural", "probability": reference}, reference
        candidate = memory.hypothesis_forecast(
            point, instruments, identity, lambda ids: self.ledger.receipt_sources(name, revision, ids))
        return revision, candidate, reference

    def memory_comparison(self, name, point, instruments, identity, *, policy_version):
        revision, memory, temporal, policy = self._view(name)
        if not memory.learned_memory_comparison:
            raise ServiceError(404, "comparison_unavailable", "This scope has no approved learned memory comparison.")
        if not may_forecast(temporal, policy, policy_version):
            return revision, None, None
        learned, reference = memory.memory_comparison(
            point, instruments, identity, lambda ids: self.ledger.receipt_sources(name, revision, ids))
        return revision, learned, reference

    def revision_comparison(self, name, query, identity):
        memory = self.templates[name]
        contract = memory.paired_revision
        if contract is None:
            raise ServiceError(404, "revision_comparison_unavailable", "This scope has no approved paired revision comparison.")
        revision, state = self.ledger.get(name)
        if "temporal" in state:
            memory = memory.replay(state)
        _, _, temporal, policy = self._prepared_view(revision, state, memory)
        if len(state["policy_versions"]) < 2 or not may_forecast(temporal, policy, query["policy_version"]):
            return revision, None
        return revision, contract.forecast(memory.reader, state["revision_pairs"], query["policy_version"], query, identity)

    def plan(self, name):
        revision, memory, temporal, policy = self._view(name)
        plan = None
        if may_forecast(temporal, policy, policy.get("policy_version")):
            check = memory.plan(read_sources=lambda ids: self.ledger.receipt_sources(name, revision, ids))
            plan = planned(name, memory.snapshot(), revision, check)
        return {"revision": revision, "plan": plan, **policy}

    def temporal_plan(self, name):
        revision, _, temporal, policy = self._view(name)
        if temporal is None:
            raise ServiceError(404, "temporal_unavailable", "This scope has no temporal workflow.")
        phase = temporal.state["phase"]
        if phase == "active" and not temporal.active():
            phase = "invalidated"
        return {"revision": revision, "epoch": temporal.state["epoch"], "phase": phase,
                "plan": temporal_plan(temporal, revision), **policy}

    def measurement_plan(self, name):
        revision, memory, temporal, policy = self._view(name)
        if policy and policy["policy_version"] is None:
            return {"revision": revision, "plan": None, **policy}
        if temporal is not None and not temporal.active():
            memory = temporal.measurement_projection()
            if memory is None:
                return {"revision": revision, "plan": None, **policy}
        candidates = memory.measurement_candidates()
        plan = None
        if candidates:
            names, descriptions = zip(*sorted(candidates, key=lambda item: item[1]), strict=True)
            choice = memory.reader.prepare_instrument_ranking(self.ledger, memory.instrumentation["purpose"], descriptions)[0]
            instrument = names[choice]
            state = memory.snapshot()
            plan = {"instrument": instrument, "point_count": memory.point_count, "schema_sha256": state["schema_sha256"],
                    "plan_sha256": self._measurement_ticket(state, revision, instrument)}
            decimal = memory.instrumentation.get("decimal_channels", {}).get(instrument)
            if decimal is not None:
                plan["decimal"] = dict(decimal)
            diagnostics = memory.instrumentation.get("stage_diagnostics", {})
            stage_channels = diagnostics.get("channels", {})
            stage = stage_channels.get(instrument)
            if stage is not None:
                plan.update(sample_format=STAGE_MEASUREMENT, stage=stage.copy())
                if instrument in memory.stage_group:
                    plan["stage_group"] = {name: stage_channels[name].copy() for name in sorted(memory.stage_group)}
                if "signing_public_key" in diagnostics:
                    plan["stage_signature_required"] = True
                if "adaptive_route" in diagnostics:
                    plan.update(sample_format=ADAPTIVE_STAGE_MEASUREMENT, signing_public_key=diagnostics["signing_public_key"],
                                adaptive_route=deepcopy(diagnostics["adaptive_route"]))
            elif memory.require_versioned_measurements:
                plan["sample_format"] = "versioned"
        return {"revision": revision, "plan": plan, **policy}

    def _measurement_ticket(self, state, revision, instrument):
        binding = canonical(["rtm/read-only-measurement/1", state["scope"], revision, state["schema_sha256"],
                             state["grid_sha256"], state.get("instrument_catalog_sha256"), instrument])
        return hmac.digest(self._measurement_key, binding.encode(), "sha256").hex()

    def append(self, name, event):
        view = None

        def apply(state, event, revision):
            nonlocal view
            memory = self._apply_live(state, event, revision)
            view = self._prepared_view(revision + 1, state, memory)

        result = self.ledger.append(name, validate_event(event), apply)
        if view is not None:
            self._remember_view(name, view)
        return result

    def _apply_live(self, state, event, revision):
        if event["type"] == "measure" and not hmac.compare_digest(
                self._measurement_ticket(state, revision, event["instrument"]), event["plan_sha256"]):
            raise ServiceError(409, "stale_measurement", "The measurement does not match a plan from this process and revision.")
        return self._apply(state, event, revision)

    def _adaptive_measurements(self, name, diagnostics, event, requested):
        spec = diagnostics["adaptive_route"]
        pairs = event.get("adaptive_readings")
        if pairs is None:
            raise ServiceError(409, "adaptive_readings_required", "This instrument requires both signed route readings.")
        if len(pairs) != len(spec["witness_requests"]):
            raise ServiceError(409, "stage_receipt_conflict", "The readings do not cover the approved diagnostic grid.")
        key, plan = diagnostics["signing_public_key"], event["plan_sha256"]
        values = {channel: [] for channel in sorted(diagnostics["channels"])}
        attempts = set()
        for point, pair in enumerate(pairs):
            first, second = pair["witness"], pair["challenge"]
            _, identity, digest, first_value = resolve_challenge(spec, plan, first, point, requested, name, key)
            instance = first["policy_instance_sha256"] if spec.get("require_same_policy_instance") else None
            receipt = accept_challenge(second, point, requested, name, key, identity, digest, policy_instance=instance)
            pair_attempts = {first["receipt"]["attempt"], receipt["attempt"]}
            if len(pair_attempts) != 2 or attempts & pair_attempts:
                raise ToolProtocolError("A signed attempt must identify just one planned read.")
            attempts.update(pair_attempts)
            for channel, settings in diagnostics["channels"].items():
                if first_value is not None and channel == first_value[0]:
                    values[channel].append(first_value[1])
                else:
                    values[channel].append(stage_measurement_value(second, point, requested, scope=name,
                                                                   request_sha256=identity, settings=settings))
        return values

    def _measurement_values(self, name, memory, event, requested):
        diagnostics = (memory.instrumentation or {}).get("stage_diagnostics", {})
        instrument = event["instrument"]
        channels = diagnostics.get("channels", {})
        stages = event.get("stage_readings")
        if instrument in channels and "adaptive_route" in diagnostics:
            try:
                return self._adaptive_measurements(name, diagnostics, event, requested)
            except ToolProtocolError as exc:
                raise ServiceError(409, "stage_receipt_conflict", str(exc)) from exc
        if "adaptive_readings" in event:
            raise ServiceError(409, "adaptive_readings_unavailable", "This instrument has no adaptive route diagnostic.")
        if instrument in channels:
            if stages is None:
                raise ServiceError(409, "stage_readings_required", "This instrument requires completed stage transition receipts.")
            identities = diagnostics["request_sha256"]
            if len(stages) != len(identities):
                raise ServiceError(409, "stage_receipt_conflict", "The readings do not cover the approved diagnostic grid.")
            names = sorted(memory.stage_group) if instrument in memory.stage_group else (instrument,)
            try:
                verify_stage_signatures(stages, event["plan_sha256"], diagnostics.get("signing_public_key"))
                values = {
                    channel: [
                        stage_measurement_value(reading, point, requested, scope=name, request_sha256=identity,
                                                settings=channels[channel])
                        for point, (reading, identity) in enumerate(zip(stages, identities, strict=True))
                    ] for channel in names
                }
            except ToolProtocolError as exc:
                raise ServiceError(409, "stage_receipt_conflict", str(exc)) from exc
            attempts = {reading["receipt"]["attempt"] for reading in stages}
            if len(attempts) != len(stages):
                raise ServiceError(409, "stage_receipt_conflict", "A diagnostic attempt must identify one approved point.")
            return values
        if stages is not None:
            raise ServiceError(409, "stage_readings_unavailable", "This instrument has no approved stage diagnostic.")
        readings = event.get("readings")
        if readings is None:
            if memory.require_versioned_measurements:
                raise ServiceError(409, "versioned_readings_required", "Every reading must carry its provider policy version.")
            return {instrument: event["values"]}
        if requested is None or any(reading["policy_version"] != requested for reading in readings):
            raise ServiceError(409, "measurement_policy_changed", "Readings must all match the active tool policy version.")
        return {instrument: [reading["value"] for reading in readings]}

    def _apply(self, state, event, revision):
        if event["schema_sha256"] != state["schema_sha256"]:
            raise ServiceError(409, "schema_changed", "The registered declaration hash has changed.")
        name = state["scope"]
        memory = self.templates[name].replay(state)
        kind = event["type"]
        temporal = TemporalWorkflow(state["temporal"], memory) if "temporal" in state else None
        versions = state["policy_versions"] if memory.bind_policy_version else None
        requested = event.get("policy_version")
        if versions is None:
            if requested is not None:
                raise ServiceError(409, "policy_binding_unavailable", "This scope does not bind evidence to a policy version.")
        elif kind == "policy_epoch":
            if requested in versions:
                raise ServiceError(409, "policy_version_reused", "A recorded policy version cannot start another evidence epoch.")
            versions.append(requested)
            if "revision_pairs" in state:
                state["revision_pairs"] = {}
            if temporal is not None:
                state["temporal"] = initial(temporal.state["epoch"] + 1)
            reset = memory.fresh_projection([])
            state.update(reset.snapshot())
            return reset
        elif not versions or requested != versions[-1]:
            raise ServiceError(409, "evidence_policy_version_conflict", "Evidence must match the active policy version.")
        if kind in PAIR_EVENTS:
            if memory.paired_revision is None:
                raise ServiceError(404, "revision_comparison_unavailable", "This scope has no approved paired revision comparison.")
            memory.paired_revision.apply(state["revision_pairs"], versions, event)
            return memory
        receipt_correction = kind == "correct" and (memory.require_correction_receipts or memory.failure_codes is not None)
        failure_code = None
        if memory.require_execution_receipts and (kind in EXECUTIONS or receipt_correction):
            receipt = event.get("receipt")
            if receipt is None:
                raise ServiceError(409, "execution_receipt_required", "This scope requires a completed provider receipt.")
            point = event.get("point")
            if receipt_correction:
                records = state["evidence"] + state.get("temporal", {}).get("records", [])
                point = next((record["point"] for identity, record in records if identity == event["target"]), -1)
            if (not valid_execution_receipt(receipt) or receipt["scope"] != name or receipt["policy_version"] != requested
                    or receipt["attempt"] != event["event_id"] or receipt["outcome"] != event["rejected"]
                    or receipt["request_sha256"] != memory.execution_request_identity(point)):
                raise ServiceError(409, "execution_receipt_conflict", "The receipt does not match this approved execution.")
            failure_code = receipt.get("failure_code")
            try:
                memory.validate_failure_code(event["rejected"], failure_code)
            except ValueError as exc:
                raise ServiceError(409, "execution_failure_code_conflict", str(exc)) from exc
        elif "receipt" in event:
            raise ServiceError(409, "execution_receipts_unavailable", "This scope has no binding for provider receipts.")
        working_measurement = temporal is not None and (
            (kind == "measure" and temporal.state["phase"] == "measuring")
            or (kind == "unmeasure" and temporal.state["phase"] in ("measuring", "refining")))
        if kind in ("temporal_result", "temporal_reset") and temporal is None:
            raise ServiceError(404, "temporal_unavailable", "This scope has no temporal workflow.")
        if (kind in ("probe", "measure", "unmeasure") and temporal is not None
                and not working_measurement and not temporal.active()):
            raise ServiceError(409, "temporal_step_required", "Resolve the current temporal step before updating this scope.")
        try:
            if kind == "observe":
                if event["point"] >= memory.point_count:
                    raise ValueError("Unknown point.")
                if temporal is None:
                    memory.observe(event["event_id"], event["point"], event["rejected"], failure_code=failure_code)
                else:
                    temporal.observe(event["event_id"], event["point"], event["rejected"], failure_code=failure_code)
            elif kind == "temporal_result":
                plan = temporal_plan(temporal, revision)
                if plan is None or plan["point"] != event["point"] or plan["plan_sha256"] != event["plan_sha256"]:
                    raise ServiceError(409, "stale_temporal_plan", "This result does not match the current temporal step.")
                if event.get("measurements", {}) != plan.get("measurements", {}):
                    raise ServiceError(409, "temporal_measurements_changed",
                                       "The refinement was not executed under the registered measurements.")
                temporal.result(event["event_id"], plan, event["rejected"], failure_code=failure_code)
            elif kind == "temporal_reset":
                temporal.reset()
            elif kind == "probe":
                def read_sources(identities):
                    return self.ledger.receipt_sources(name, revision, identities)

                check = memory.plan(read_sources=read_sources)
                plan = planned(name, state, revision, check)
                if plan is None or plan["point"] != event["point"] or plan["plan_sha256"] != event["plan_sha256"]:
                    raise ServiceError(409, "stale_probe", "The intervention is not the approved plan at this revision.")
                if event["source"] in check.independent_of_sources:
                    raise ServiceError(409, "probe_source_conflict", "This intervention requires an independent source.")
                memory.record(event["event_id"], check, event["rejected"], failure_code=failure_code,
                              read_sources=read_sources)
            elif kind == "correct":
                if temporal is None:
                    memory.correct(event["target"], event["rejected"], failure_code=failure_code)
                else:
                    temporal.amend(event["target"], event["rejected"], failure_code=failure_code)
            elif kind == "measure":
                updates = self._measurement_values(name, memory, event, requested)
                if working_measurement:
                    temporal.measure(updates)
                else:
                    memory.measure_channels(updates)
            elif kind == "unmeasure":
                if working_measurement:
                    temporal.unmeasure(event["instrument"])
                else:
                    memory.unmeasure(event["instrument"])
            elif temporal is None:
                memory.retract(event["target"])
            else:
                temporal.amend(event["target"])
        except (KeyError, ValueError) as exc:
            raise ServiceError(422, "invalid_evidence", "The execution evidence cannot be applied.") from exc
        state.update(memory.snapshot())
        return memory

    def audit(self, *, prefix_revisions=None):
        return self.ledger.audit(self._apply, prefix_revisions=prefix_revisions,
                                 initialize=lambda state: initial_snapshot(self.templates[state["scope"]].replay(state)))
