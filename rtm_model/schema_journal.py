"""SQLite-backed evidence transactions for named schema scopes."""

from hashlib import sha256
import hmac
import logging
import re
from secrets import token_bytes
from threading import RLock
from time import time_ns

from rtm_service.ledger import ServiceError, canonical
from rtm_service.memory import identifier, require, shape, text

from .schema_temporal import TemporalWorkflow, initial

EVENTS = {"observe": ("point", "rejected"), "probe": ("point", "rejected", "plan_sha256"),
          "correct": ("target", "rejected"), "retract": ("target",),
          "measure": ("instrument", "values", "plan_sha256"), "unmeasure": ("instrument",),
          "temporal_result": ("point", "rejected", "plan_sha256"), "temporal_reset": ()}
INSTRUMENT_RECEIPT_TTL_MS = 30_000


def validate_event(event):
    require(isinstance(event, dict) and isinstance(event.get("type"), str) and event["type"] in EVENTS,
            "Unknown schema evidence event type.")
    optional = ("measurements",) if event["type"] == "temporal_result" and "measurements" in event else ()
    shape(event, ("event_id", "expected_revision", "type", "schema_sha256", "source", *EVENTS[event["type"]], *optional))
    identifier(event["event_id"])
    text(event["source"])
    require(type(event["expected_revision"]) is int and 0 <= event["expected_revision"] < 2**63 - 1,
            "Invalid expected revision.")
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
    if optional:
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
            snapshots[name] = memory.snapshot()
            if memory.temporal_probes is not None:
                snapshots[name]["temporal"] = initial()
        if create:
            self.ledger.create_snapshots(snapshots)
        elif any(self.ledger.initial(name) != snapshot for name, snapshot in snapshots.items()):
            raise ValueError("The audited case does not match its initial binding.")

    def prewarm(self):
        readers = {id(memory.reader): memory.reader for memory in self.templates.values()}
        projected = {id(memory.reader) for memory in self.templates.values() if memory.hypothesis_slots is not None}
        for identity, reader in readers.items():
            source = reader.prepare_schema_outcomes(self.ledger)
            logging.getLogger("uvicorn.error").info("Schema decoder calibration: %s", source)
            if identity in projected:
                source = reader.prepare_hypothesis_outcomes(self.ledger)
                logging.getLogger("uvicorn.error").info("Hypothesis decoder calibration: %s", source)
        for memory in self.templates.values():
            memory.prewarm()

    def _view(self, name):
        revision, state = self.ledger.get(name)
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None and cached[0] == revision:
                return cached
            memory = self.templates[name].replay(state)
            temporal = TemporalWorkflow(state["temporal"], memory) if "temporal" in state else None
            view = (revision, memory, temporal)
            if cached is None or cached[0] < revision:
                self._cache[name] = view
            return view

    def model_at(self, name):
        revision, memory, _ = self._view(name)
        return revision, memory

    def forecast(self, name, point, instruments=None):
        revision, memory, temporal = self._view(name)
        if temporal is not None and not temporal.active():
            return revision, None
        _, probability = memory.forecast_measurement(point, instruments)
        return revision, probability

    def hypothesis_forecast(self, name, point, instruments, identity):
        revision, memory, temporal = self._view(name)
        if memory.hypothesis_slots is None:
            raise ServiceError(404, "hypothesis_projection_unavailable", "This scope has no approved hypothesis prior.")
        if temporal is not None and not temporal.active():
            return revision, None
        result = memory.hypothesis_forecast(
            point, instruments, identity, lambda ids: self.ledger.receipt_sources(name, revision, ids))
        return revision, result

    def _receipt_digest(self, name, identity, instruments, revision, expiry):
        value = canonical(["rtm/instrument-readout/1", name, identity, instruments, revision, expiry]).encode("ascii")
        return hmac.digest(self._measurement_key, value, "sha256").hex()

    def issue_instrument_receipt(self, name, identity, instruments):
        revision, _, _ = self._view(name)
        expires = time_ns() // 1_000_000 + INSTRUMENT_RECEIPT_TTL_MS
        return {"revision": revision, "expires_at_ms": expires,
                "sha256": self._receipt_digest(name, identity, instruments, revision, expires)}

    def _current_instrument_receipt(self, name, identity, instruments, revision, receipt):
        if not isinstance(receipt, dict) or receipt.keys() != {"revision", "expires_at_ms", "sha256"}:
            return False
        expires, digest = receipt["expires_at_ms"], receipt["sha256"]
        current = time_ns() // 1_000_000
        return (type(receipt["revision"]) is int and receipt["revision"] == revision
                and type(expires) is int and 0 < expires - current <= INSTRUMENT_RECEIPT_TTL_MS
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
                and hmac.compare_digest(digest, self._receipt_digest(name, identity, instruments, revision, expires)))

    def paired_forecast(self, name, point, instruments, identity, *, fallback_only=False, receipt=None, require_receipt=False):
        revision, memory, temporal = self._view(name)
        if temporal is not None and not temporal.active():
            return revision, None, None
        _, reference = memory.forecast_measurement(point, instruments)
        if fallback_only and reference is not None:
            return revision, {"status": "structural", "probability": reference}, reference
        if require_receipt and not self._current_instrument_receipt(name, identity, instruments, revision, receipt):
            return revision, None, reference
        candidate = memory.hypothesis_forecast(
            point, instruments, identity, lambda ids: self.ledger.receipt_sources(name, revision, ids))
        return revision, candidate, reference

    def plan(self, name):
        revision, memory, temporal = self._view(name)
        if temporal is not None and not temporal.active():
            return {"revision": revision, "plan": None}
        return {"revision": revision, "plan": planned(name, memory.snapshot(), revision, memory.plan())}

    def temporal_plan(self, name):
        revision, _, temporal = self._view(name)
        if temporal is None:
            raise ServiceError(404, "temporal_unavailable", "This scope has no temporal workflow.")
        phase = temporal.state["phase"]
        if phase == "active" and not temporal.active():
            phase = "invalidated"
        return {"revision": revision, "epoch": temporal.state["epoch"], "phase": phase,
                "plan": temporal_plan(temporal, revision)}

    def measurement_plan(self, name):
        revision, memory, temporal = self._view(name)
        if temporal is not None and not temporal.active():
            memory = temporal.measurement_projection()
            if memory is None:
                return {"revision": revision, "plan": None}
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
        return {"revision": revision, "plan": plan}

    def _measurement_ticket(self, state, revision, instrument):
        binding = canonical(["rtm/read-only-measurement/1", state["scope"], revision, state["schema_sha256"],
                             state["grid_sha256"], state.get("instrument_catalog_sha256"), instrument])
        return hmac.digest(self._measurement_key, binding.encode(), "sha256").hex()

    def append(self, name, event):
        return self.ledger.append(name, validate_event(event), self._apply_live)

    def _apply_live(self, state, event, revision):
        if event["type"] == "measure" and not hmac.compare_digest(
                self._measurement_ticket(state, revision, event["instrument"]), event["plan_sha256"]):
            raise ServiceError(409, "stale_measurement", "The measurement does not match a plan from this process and revision.")
        self._apply(state, event, revision)

    def _apply(self, state, event, revision):
        if event["schema_sha256"] != state["schema_sha256"]:
            raise ServiceError(409, "schema_changed", "The registered declaration hash has changed.")
        name = state["scope"]
        memory = self.templates[name].replay(state)
        kind = event["type"]
        temporal = TemporalWorkflow(state["temporal"], memory) if "temporal" in state else None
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
                    memory.observe(event["event_id"], event["point"], event["rejected"])
                else:
                    temporal.observe(event["event_id"], event["point"], event["rejected"])
            elif kind == "temporal_result":
                plan = temporal_plan(temporal, revision)
                if plan is None or plan["point"] != event["point"] or plan["plan_sha256"] != event["plan_sha256"]:
                    raise ServiceError(409, "stale_temporal_plan", "This result does not match the current temporal step.")
                if event.get("measurements", {}) != plan.get("measurements", {}):
                    raise ServiceError(409, "temporal_measurements_changed",
                                       "The refinement was not executed under the registered measurements.")
                temporal.result(event["event_id"], plan, event["rejected"])
            elif kind == "temporal_reset":
                temporal.reset()
            elif kind == "probe":
                check = memory.plan()
                plan = planned(name, state, revision, check)
                if plan is None or plan["point"] != event["point"] or plan["plan_sha256"] != event["plan_sha256"]:
                    raise ServiceError(409, "stale_probe", "The intervention is not the approved plan at this revision.")
                memory.record(event["event_id"], check, event["rejected"])
            elif kind == "correct":
                if temporal is None:
                    memory.correct(event["target"], event["rejected"])
                else:
                    temporal.amend(event["target"], event["rejected"])
            elif kind == "measure":
                if working_measurement:
                    temporal.measure(event["instrument"], event["values"])
                else:
                    memory.measure(event["instrument"], event["values"])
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

    def audit(self):
        def initialize(state):
            snapshot = self.templates[state["scope"]].replay(state).snapshot()
            if "temporal_probe_points" in snapshot:
                snapshot["temporal"] = initial()
            return snapshot

        return self.ledger.audit(self._apply, initialize=initialize)
