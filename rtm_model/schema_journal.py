"""SQLite-backed evidence transactions for named schema scopes."""

from hashlib import sha256
import logging
from threading import RLock

from rtm_service.ledger import ServiceError, canonical
from rtm_service.memory import identifier, require, shape, text


EVENTS = {"observe": ("point", "rejected"), "probe": ("point", "rejected", "plan_sha256"),
          "correct": ("target", "rejected"), "retract": ("target",)}


def validate_event(event):
    require(isinstance(event, dict) and isinstance(event.get("type"), str) and event["type"] in EVENTS,
            "Unknown schema evidence event type.")
    shape(event, ("event_id", "expected_revision", "type", "schema_sha256", "source", *EVENTS[event["type"]]))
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
    return event


def planned(name, state, revision, check):
    if check is None:
        return None
    plan = {"anchor": check.anchor, "point": check.point, "schema_sha256": state["schema_sha256"]}
    binding = canonical([name, revision, state["grid_sha256"], state["weights_sha256"], plan])
    return {**plan, "plan_sha256": sha256(binding.encode()).hexdigest()}


class SchemaJournal:
    def __init__(self, ledger, cases, *, create=True):
        self.ledger = ledger
        self.templates = {name: memory for name, (_schema, memory) in cases.items()}
        self._cache = {}
        self._lock = RLock()
        snapshots = {}
        for name, memory in self.templates.items():
            if memory.scope != name:
                raise ValueError("Durable scope must match the registered memory name.")
            snapshots[name] = memory.snapshot()
        if create:
            self.ledger.create_snapshots(snapshots)
        elif any(self.ledger.initial(name) != snapshot for name, snapshot in snapshots.items()):
            raise ValueError("The audited case does not match its initial binding.")

    def prewarm(self):
        readers = {id(memory.reader): memory.reader for memory in self.templates.values()}
        for reader in readers.values():
            source = reader.prepare_schema_outcomes(self.ledger)
            logging.getLogger("uvicorn.error").info("Schema decoder calibration: %s", source)
        for memory in self.templates.values():
            memory.prewarm()

    def model_at(self, name):
        revision, state = self.ledger.get(name)
        with self._lock:
            cached = self._cache.get(name)
            if cached is not None and cached[0] == revision:
                return revision, cached[1]
            memory = self.templates[name].replay(state)
            if cached is None or cached[0] < revision:
                self._cache[name] = revision, memory
            return revision, memory

    def forecast(self, name, point):
        revision, memory = self.model_at(name)
        _, probability = memory.forecast_measurement(point)
        return revision, probability

    def plan(self, name):
        revision, memory = self.model_at(name)
        return {"revision": revision, "plan": planned(name, memory.snapshot(), revision, memory.plan())}

    def append(self, name, event):
        return self.ledger.append(name, validate_event(event), self._apply)

    def _apply(self, state, event, revision):
        if event["schema_sha256"] != state["schema_sha256"]:
            raise ServiceError(409, "schema_changed", "The registered declaration hash has changed.")
        name = state["scope"]
        memory = self.templates[name].replay(state)
        kind = event["type"]
        try:
            if kind == "observe":
                memory.observe(event["event_id"], event["point"], event["rejected"])
            elif kind == "probe":
                check = memory.plan()
                plan = planned(name, state, revision, check)
                if plan is None or plan["point"] != event["point"] or plan["plan_sha256"] != event["plan_sha256"]:
                    raise ServiceError(409, "stale_probe", "The intervention is not the approved plan at this revision.")
                memory.record(event["event_id"], check, event["rejected"])
            elif kind == "correct":
                memory.correct(event["target"], event["rejected"])
            else:
                memory.retract(event["target"])
        except (KeyError, ValueError) as exc:
            raise ServiceError(422, "invalid_evidence", "The execution evidence cannot be applied.") from exc
        state.update(memory.snapshot())

    def audit(self):
        return self.ledger.audit(self._apply, initialize=lambda state: self.templates[state["scope"]].replay(state).snapshot())
