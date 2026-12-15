"""Durable workflow for corroborating and refining a change in tool behavior."""

from rtm_service.ledger import ServiceError

from .discovery import Evidence

ACTIVITY_GAP = 5
REFINEMENT_BUDGET = 4
MAX_INVESTIGATION_RECORDS = 128


def initial(epoch=0, proof=()):
    return {"phase": "active", "epoch": epoch, "proof": list(proof)}


class TemporalWorkflow:
    def __init__(self, state, memory):
        self.state = state
        self.memory = memory

    def active(self):
        if self.state["phase"] != "active":
            return False
        proof = self.state["proof"]
        if not proof:
            return True
        records = self.memory.evidence_for(identity for identity, _ in proof)
        return all(record is not None and self._response(record.rejected, record.failure_code) == outcome
                   for record, (_, outcome) in zip(records, proof, strict=True))

    def _response(self, rejected, failure_code):
        if self.memory.track_failure_transitions and failure_code is not None:
            return failure_code
        return rejected

    def _previous(self, point):
        if self.memory.track_failure_transitions:
            observed = self.memory.execution_outcome(point)
            if observed is not None:
                return self._response(observed["outcome"], observed.get("failure_code"))
        return self.memory.agreed_outcome(point)

    @staticmethod
    def _matches_previous(previous, observed):
        return previous == observed or (previous == 1 and isinstance(observed, str))

    def plan(self):
        phase = self.state["phase"]
        if phase == "early":
            return {"kind": "recheck", "point": self.state["records"][-1][1]["point"]}
        if phase == "late":
            return {"kind": "confirm", "point": self.state["witnesses"][len(self.state["late"])][0]}
        if phase == "refining":
            check = self._projection().plan(self.memory.temporal_probes)
            if check is not None:
                step = {"kind": "refine", "point": check.point, "anchor": check.anchor}
                measured = self.state.get("measurements", {})
                if measured:
                    step["measurements"] = {name: channel[check.point] for name, channel in measured.items()}
                return step
        return None

    def observe(self, identity, point, rejected, *, failure_code=None):
        phase = self.state["phase"]
        observed = self._response(rejected, failure_code)
        previous = self._previous(point) if phase in ("active", "seeking") else None
        changed = previous is not None and not self._matches_previous(previous, observed)
        if phase == "active":
            if not self.active():
                raise ServiceError(409, "temporal_proof_changed", "Correct the invalidated evidence or reset this epoch.")
            if not changed:
                self.memory.observe(identity, point, rejected, failure_code=failure_code)
                return
            self.state.update(phase="seeking", records=[], witnesses=[], activity=[], late=[])
        elif phase not in ("seeking", "cooling"):
            raise ServiceError(409, "temporal_step_required", "Resolve the current temporal step before adding activity.")

        self._add(identity, point, rejected, failure_code=failure_code)
        if self.state["phase"] == "unresolved":
            return
        witnesses = {witness[0] for witness in self.state["witnesses"]}
        if phase == "cooling":
            activity = self.state["activity"]
            if point not in witnesses and point not in activity:
                activity.append(point)
            if len(activity) >= ACTIVITY_GAP:
                self.state["phase"] = "late"
        elif point not in witnesses and changed:
            self.state["phase"] = "early"

    def result(self, identity, plan, rejected, *, failure_code=None):
        phase = self.state["phase"]
        point = plan["point"]
        response = self._response(rejected, failure_code)
        if phase == "early":
            observed = self.state["records"][-1]
            first = self._response(observed[1]["rejected"], observed[1].get("failure_code"))
            previous = self._previous(point) if self.memory.track_failure_transitions else None
            if response != first:
                if self.memory.track_failure_transitions and not self._matches_previous(previous, response):
                    self._add(identity, point, rejected, "intervention", failure_code=failure_code)
                    self.state["phase"] = "unresolved"
                    return
                self.state["records"].pop()
                if not self.state["witnesses"]:
                    self._active()
                    return
            else:
                self._add(identity, point, rejected, "intervention", failure_code=failure_code)
                witness = [point, response, observed[0], identity]
                if self.memory.track_failure_transitions:
                    witness.append(previous)
                self.state["witnesses"].append(witness)
            if self.state["phase"] != "unresolved":
                self.state["phase"] = "cooling" if len(self.state["witnesses"]) == 2 else "seeking"
        elif phase == "late":
            self._add(identity, point, rejected, "intervention", failure_code=failure_code)
            if self.state["phase"] == "unresolved":
                return
            self.state["late"].append([identity, response])
            if len(self.state["late"]) == 2:
                self._confirm()
        else:
            self._add(identity, point, rejected, "intervention", failure_code=failure_code)
            if self.state["phase"] != "unresolved":
                self.state["refinements"] += 1
                self._refine_or_activate()

    def _confirm(self):
        witnesses = self.state["witnesses"]
        expected = [row[1] for row in witnesses]
        observed = [row[1] for row in self.state["late"]]
        previous = [row[4] for row in witnesses] if self.memory.track_failure_transitions else [1 - value for value in expected]
        if all(self._matches_previous(prior, value) for prior, value in zip(previous, observed, strict=True)):
            self._active()
        elif observed == expected:
            self.state.update(phase="refining", refinements=0)
            self._refine_or_activate()
        else:
            self.state["phase"] = "unresolved"

    def _projection(self):
        return self.memory.fresh_projection(self.state["records"], measurements=self.state.get("measurements"))

    def _refine_or_activate(self):
        if self.memory.track_failure_transitions and not self._consistent_responses():
            self.state["phase"] = "unresolved"
            return
        projection = self._projection()
        labels = {record["rejected"] for _, record in self.state["records"]}
        if labels != {0, 1} or not projection.has_hypotheses():
            self.state["phase"] = "measuring" if projection.measurement_candidates() else "unresolved"
            return
        if self.state["refinements"] < REFINEMENT_BUDGET and projection.plan(self.memory.temporal_probes) is not None:
            self.state["phase"] = "refining"
            return
        proof = [[identity, row[1]] for row in self.state["witnesses"] for identity in row[2:4]]
        proof.extend(self.state["late"])
        self.memory.restore(projection.snapshot())
        self._active(advance=True, proof=proof)

    def _consistent_responses(self):
        responses = {}
        for _, record in self.state["records"]:
            value = self._response(record["rejected"], record.get("failure_code"))
            if responses.setdefault(record["point"], value) != value:
                return False
        return True

    def measurement_projection(self):
        return self._projection() if self.state["phase"] == "measuring" else None

    def measure(self, instrument, values):
        projection = self.measurement_projection()
        if projection is None:
            raise ValueError("The temporal projection is not awaiting a new measurement.")
        projection.measure(instrument, values)
        self.state["measurements"] = projection.snapshot()["measured"]
        self._refine_or_activate()

    def unmeasure(self, instrument):
        projection = self._projection()
        projection.unmeasure(instrument)
        self.state["measurements"] = projection.snapshot()["measured"]
        self._refine_or_activate()

    def _active(self, *, advance=False, proof=None):
        state = initial(self.state["epoch"] + int(advance), self.state["proof"] if proof is None else proof)
        self.state.clear()
        self.state.update(state)

    def _add(self, identity, point, result, kind="observation", *, failure_code=None):
        if len(self.state["records"]) == MAX_INVESTIGATION_RECORDS:
            self.state["phase"] = "unresolved"
            return
        row = Evidence(point, result, kind, failure_code)
        self.state["records"].append([identity, row.snapshot()])

    def reset(self):
        if self.active():
            raise ServiceError(409, "temporal_epoch_active", "The active epoch has no unresolved evidence.")
        self.memory.restore(self.memory.fresh_projection([]).snapshot())
        self._active(advance=True, proof=[])

    def amend(self, identity, rejected=None, *, failure_code=None):
        if self.state["phase"] != "active":
            for i, (candidate, row) in enumerate(self.state["records"]):
                if identity == candidate:
                    if rejected is None:
                        del self.state["records"][i]
                    else:
                        self.state["records"][i][1] = Evidence(row["point"], rejected, row["kind"], failure_code).snapshot()
                    self.state["phase"] = "unresolved"
                    return
            self.state["phase"] = "unresolved"
        if rejected is None:
            self.memory.retract(identity)
        else:
            self.memory.correct(identity, rejected, failure_code=failure_code)
