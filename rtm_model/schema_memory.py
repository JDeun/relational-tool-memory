"""Revisioned schema discovery state connected to the trained Qwen reader."""

import json
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from threading import RLock

import torch
from torch import nn

from rtm_service.ledger import ServiceError
from rtm_service.versioned_execution import (
    valid_attempt,
    valid_failure_code,
    valid_stage_projection,
)

from .discovery import Discovery, Evidence
from .hypothesis_slots import HypothesisSlots, ThreeRoleBelief
from .joint_probes import adaptive_check, complete_grid_check, joint_evidence
from .memory import CAPABILITIES, MAX_OBSERVATIONS, Observation
from .request_condition import RequestConditionGrid, condition_candidates
from .schema_relation import (
    confirmation_candidates,
    select_relation_instruments,
    supported_relation,
)


class SchemaRTM(nn.Module):
    def __init__(self, reader, schema_digest, points, *, compound=False, scope=None, instrumentation=None,
                 temporal_probes=None, bounded_forecast=False, allow_probe_paths=False, relation_projection=None, hypothesis_prior=None,
                 request_identities=None, bind_policy_version=False, require_versioned_measurements=False,
                 confirm_instrument_roles=False,
                 require_execution_receipts=False, require_correction_receipts=False, failure_codes=None, track_failure_transitions=False,
                 learned_memory_comparison=False, axis_memory=None, joint_hypothesis_readout=False, adaptive_joint_probes=False,
                 require_complete_joint_grid=False, three_role_joint_readout=False, discover_request_condition=False,
                 condition_requests=None, prioritize_condition_contrasts=False, compound_request_conditions=False, paired_revision=None,
                 _discovery_geometry=None, _condition_candidates=None):
        super().__init__()
        self.reader = reader
        self.scope = reader.scope if scope is None else scope
        self.schema_digest = schema_digest
        self.compound = compound
        self._points = tuple(dict(point) for point in points)
        self.instrumentation = deepcopy(instrumentation)
        self._instrument_fields = {}
        if self.instrumentation is not None:
            decimal_channels = self.instrumentation.get("decimal_channels", {})
            for name in self.instrumentation["channels"]:
                field = ("instrument", name)
                if name in decimal_channels:
                    units = decimal_channels[name]
                    field = ("decimal", units["unit"], str(units["places"]), *field)
                self._instrument_fields[name] = field
        if type(bounded_forecast) is not bool:
            raise ValueError("Expected a Boolean bounded forecast setting.")
        if type(allow_probe_paths) is not bool:
            raise ValueError("Expected a Boolean probe path setting.")
        if type(confirm_instrument_roles) is not bool or (confirm_instrument_roles and
                (relation_projection is None or relation_projection.automatic_count != 2)):
            raise ValueError("Role confirmation requires two automatic instrument roles.")
        if type(bind_policy_version) is not bool:
            raise ValueError("Expected a Boolean policy version binding setting.")
        if paired_revision is not None and (not bind_policy_version or not require_execution_receipts):
            raise ValueError("Paired revision comparisons require versioned execution receipts.")
        self.paired_revision = paired_revision
        if type(require_versioned_measurements) is not bool or (require_versioned_measurements
                and (not bind_policy_version or instrumentation is None)):
            raise ValueError("Versioned measurements require a policy-bound scope with registered instruments.")
        self.stage_group = frozenset()
        if self.instrumentation is not None and "stage_diagnostics" in self.instrumentation:
            diagnostics = self.instrumentation["stage_diagnostics"]
            channels, identities = diagnostics["channels"], diagnostics["request_sha256"]
            if (not require_versioned_measurements or not channels or not channels.keys() <= self._instrument_fields.keys()
                    or any(self._instrument_fields[name][0] != "instrument" for name in channels)
                    or not all(map(valid_stage_projection, channels.values())) or len(identities) != self.point_count
                    or not all(map(valid_attempt, identities)) or len(set(identities)) != self.point_count):
                raise ValueError("Stage measurements require a versioned scope and a distinct diagnostic request at every point.")
            atomic = diagnostics.get("atomic", False)
            if type(atomic) is not bool or (atomic and len(channels) < 2):
                raise ValueError("Atomic stage diagnostics require at least two registered stage channels.")
            if "signing_public_key" in diagnostics and (
                    not valid_attempt(diagnostics["signing_public_key"]) or (not atomic and len(channels) != 1)):
                raise ValueError("A stage signing key requires a 32-byte public key and a single channel or atomic diagnostic.")
            if "adaptive_route" in diagnostics and (not atomic or "signing_public_key" not in diagnostics):
                raise ValueError("An adaptive route requires a signed atomic diagnostic.")
            if atomic:
                self.stage_group = frozenset(channels)
        self.bounded_forecast = bounded_forecast
        self.allow_probe_paths = allow_probe_paths
        self.confirm_instrument_roles = confirm_instrument_roles
        self.bind_policy_version = bind_policy_version
        self.require_versioned_measurements = require_versioned_measurements
        self._catalog_digest = (sha256(json.dumps(self.instrumentation, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                                if self.instrumentation is not None else None)
        self.relation_projection = relation_projection
        self.hypothesis_prior = deepcopy(hypothesis_prior)
        self.hypothesis_slots = HypothesisSlots(self.hypothesis_prior) if self.hypothesis_prior is not None else None
        if type(joint_hypothesis_readout) is not bool or (joint_hypothesis_readout and self.hypothesis_slots is None):
            raise ValueError("Joint hypothesis readout requires an approved relation prior.")
        self.joint_hypothesis_readout = joint_hypothesis_readout
        self._request_identities = tuple(request_identities or ())
        if type(require_execution_receipts) is not bool or (require_execution_receipts and not bind_policy_version):
            raise ValueError("Execution receipts require a policy-bound scope.")
        if type(require_correction_receipts) is not bool or (require_correction_receipts and not require_execution_receipts):
            raise ValueError("Correction receipts require execution receipts.")
        self._execution_binding = None
        if require_execution_receipts:
            if (len(self._request_identities) != self.point_count or not all(map(valid_attempt, self._request_identities))
                    or len(set(self._request_identities)) != self.point_count):
                raise ValueError("Execution receipt scopes require distinct raw identities for approved points.")
            payload = ["rtm/execution-grid/1", self._request_identities]
            self._execution_binding = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        self.require_execution_receipts = require_execution_receipts
        self.require_correction_receipts = require_correction_receipts
        if type(adaptive_joint_probes) is not bool or (adaptive_joint_probes and not (
                joint_hypothesis_readout and relation_projection is not None and relation_projection.automatic_count == 2
                and len(self._instrument_fields) in (2, 3)
                and all(field[0] == "instrument" for field in self._instrument_fields.values())
                and require_execution_receipts and require_versioned_measurements)):
            raise ValueError("Adaptive joint probes require two automatic roles, two or three binary candidates "
                             "and version-bound joint readout.")
        self.adaptive_joint_probes = adaptive_joint_probes
        if type(require_complete_joint_grid) is not bool or (require_complete_joint_grid and not (
                adaptive_joint_probes and len(self._instrument_fields) == 3)):
            raise ValueError("Complete joint verification requires adaptive probes and three instrument candidates.")
        self.require_complete_joint_grid = require_complete_joint_grid
        if type(three_role_joint_readout) is not bool or (three_role_joint_readout and not require_complete_joint_grid):
            raise ValueError("Three-role joint readout requires complete verification of the approved instrument grid.")
        self.three_role_joint_readout = three_role_joint_readout
        if type(discover_request_condition) is not bool or (discover_request_condition and not (
                three_role_joint_readout and condition_requests is not None and len(condition_requests) == self.point_count)):
            raise ValueError("Request condition discovery requires three-role joint readout and registered raw requests.")
        self.discover_request_condition = discover_request_condition
        self._condition_requests = tuple(condition_requests or ())
        if type(prioritize_condition_contrasts) is not bool or (prioritize_condition_contrasts and not discover_request_condition):
            raise ValueError("Prioritizing condition contrasts requires request condition discovery.")
        self.prioritize_condition_contrasts = prioritize_condition_contrasts
        if type(compound_request_conditions) is not bool or (compound_request_conditions and not discover_request_condition):
            raise ValueError("Compound request conditions require request condition discovery.")
        self.compound_request_conditions = compound_request_conditions
        if failure_codes is not None and (not require_execution_receipts or not isinstance(failure_codes, (list, tuple))
                or not 1 <= len(failure_codes) <= 32 or not all(map(valid_failure_code, failure_codes))
                or len(set(failure_codes)) != len(failure_codes)):
            raise ValueError("Failure codes require an execution-receipt scope and 1 to 32 distinct codes.")
        self.failure_codes = None if failure_codes is None else tuple(sorted(failure_codes))
        self._hypothesis_binding = None
        if relation_projection is not None and self.hypothesis_slots is None:
            raise ValueError("A relation projection requires a hypothesis prior.")
        if self.hypothesis_slots is not None:
            if relation_projection is None or len({point.get(relation_projection.capability) for point in self._points}) != 1:
                raise ValueError("A hypothesis projection must bind exactly one scoped capability.")
            if len(self._request_identities) != len(self._points):
                raise ValueError("A hypothesis projection requires one raw request identity per approved point.")
            binding = ["rtm/hypothesis-prior/2", self.hypothesis_prior, self._request_identities]
            self._hypothesis_binding = sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if relation_projection is not None:
            relation_projection.validate(self._points, self._instrument_fields.values())
        self._condition_candidates = _condition_candidates
        if compound_request_conditions and self._condition_candidates is None:
            active = [index for index, point in enumerate(self._points) if point[relation_projection.input_state] == 1]
            self._condition_candidates = condition_candidates(self._points, active, compound=True)
        if type(learned_memory_comparison) is not bool or (learned_memory_comparison and (
                self.hypothesis_slots is None or not require_execution_receipts)):
            raise ValueError("Learned memory comparison requires receipt-bound evidence and an approved relation prior.")
        if axis_memory is not None and not learned_memory_comparison:
            raise ValueError("Axis memory requires an approved learned memory comparison.")
        self.learned_memory_comparison = learned_memory_comparison
        self._axis_memory = axis_memory
        if temporal_probes is not None:
            temporal_probes = tuple(temporal_probes)
            if (not temporal_probes or
                    any(type(point) is not int or not 0 <= point < len(self._points) for point in temporal_probes)
                    or len(set(temporal_probes)) != len(temporal_probes)):
                raise ValueError("Invalid temporal refinement points.")
        self.temporal_probes = temporal_probes
        if (type(track_failure_transitions) is not bool or
                track_failure_transitions and (temporal_probes is None or self.failure_codes is None)):
            raise ValueError("Failure transitions require temporal probes and an approved failure catalog.")
        self.track_failure_transitions = track_failure_transitions
        self._point_keys = tuple(tuple(sorted(point.items())) for point in self._points)
        if temporal_probes is not None and len(set(self._point_keys)) != len(self._point_keys):
            raise ValueError("Temporal scopes require distinct measured points.")
        self._measurements = {}
        self._point_indices = self._indices(self._measurements)
        self.grid_digest = sha256(json.dumps(self._point_keys,
                                             separators=(",", ":")).encode()).hexdigest()
        self._discovery_geometry = _discovery_geometry or lru_cache(maxsize=4)(self._build_discovery_geometry)
        self._discovery = self._discovery_geometry(()).fresh()
        self._lock = RLock()
        self._decoder_scores = None
        self._hypothesis_view = None
        self._joint_grid = None
        self._request_grid = None
        self._condition_view = None
        self._learned_view = None
        self._learned_probabilities = {}
        if self.joint_hypothesis_readout:
            self._decode_hypothesis = lru_cache(maxsize=256)(reader.decode_joint_hypothesis_forecast)
        else:
            self._decode_hypothesis = lru_cache(maxsize=256)(
                lambda descriptor, probability: reader.decode_hypothesis_forecast(descriptor, probability))
        self.register_buffer("agreements", torch.full((len(self._points),), -1, dtype=torch.int8), persistent=False)
        if self.failure_codes is not None:
            self._execution_codes = {code: index for index, code in enumerate((None, *self.failure_codes))}
            self.register_buffer("execution_outcomes", torch.full((self.point_count,), -1, dtype=torch.int8), persistent=False)

    def _publish(self):
        self._hypothesis_view = None
        self._learned_view = None
        self._learned_probabilities.clear()
        if self.discover_request_condition:
            self._request_grid = None
            self._condition_view = None
        elif self.require_complete_joint_grid:
            inputs = [point[self.relation_projection.input_state] for point in self._points]
            self._joint_grid = (joint_evidence(self._discovery, self._point_keys, inputs, self._measurements)
                                if self._measurements.keys() == self._instrument_fields.keys() else None)
        self.agreements.copy_(self.agreements.new_tensor([value if value is not None else -1
                                                          for value in self._discovery.agreements()]))
        if self.failure_codes is not None:
            observed = [-1] * self.point_count
            for _, row in self._discovery.evidence:
                index = self._execution_codes[row.failure_code]
                previous = observed[row.point]
                observed[row.point] = index if previous in (-1, index) else -2
            self.execution_outcomes.copy_(self.execution_outcomes.new_tensor(observed))

    def validate_failure_code(self, rejected, failure_code):
        if failure_code is None and (not rejected or self.failure_codes is None):
            return
        if not rejected or self.failure_codes is None or failure_code not in self.failure_codes:
            raise ValueError("The execution requires a failure code from the approved scope catalog.")

    def execution_outcome(self, point):
        with self._lock:
            index = int(self.execution_outcomes[point])
            if index < 0:
                return None
            if index == 0:
                return {"outcome": 0}
            return {"outcome": 1, "failure_code": self.failure_codes[index - 1]}

    @property
    def point_count(self):
        return len(self._points)

    def execution_request_identity(self, point):
        if self.require_execution_receipts and 0 <= point < self.point_count:
            return self._request_identities[point]
        return None

    def _indices(self, channels):
        return {(point, tuple((name, channel[i]) for name, channel in sorted(channels.items()))): i
                for i, point in enumerate(self._point_keys)}

    def _build_discovery_geometry(self, channels):
        measured = {self._instrument_fields[name]: values for name, values in channels}
        grid = [{**point, **{field: values[i] for field, values in measured.items()}}
                for i, point in enumerate(self._points)]
        rules = () if self.relation_projection is None else self.relation_projection.guarded_rules(grid, measured)
        return Discovery(grid, compound=self.compound, read_only=measured, bounded_forecast=self.bounded_forecast,
                         guarded_rules=rules, allow_probe_paths=self.allow_probe_paths)

    def _reconstruct(self, channels, evidence, revision):
        restored = self._discovery_geometry(tuple(sorted(channels.items()))).fresh()
        seen = set()
        for identity, record in evidence:
            if identity in seen:
                raise ValueError("Duplicate execution identity in a snapshot.")
            seen.add(identity)
            self.validate_failure_code(record.rejected, record.failure_code)
            restored.observe(identity, record)
        if type(revision) is not int or revision < restored.revision:
            raise ValueError("Invalid snapshot revision.")
        restored.revision = revision
        return restored

    def measurement_candidates(self):
        with self._lock:
            if self.instrumentation is None:
                return ()
            needs = self._discovery.needs_measurement()
            remaining = self.instrumentation["channels"].keys() - self._measurements.keys()
            if (not needs and remaining and self._measurements
                    and self.relation_projection is not None and self.relation_projection.automatic):
                raw = self._reconstruct({}, self._discovery.evidence, self._discovery.revision)
                needs = raw.needs_measurement()
            if not needs:
                return ()
            return tuple((name, description) for name, description in sorted(self.instrumentation["channels"].items())
                         if name not in self._measurements)

    def _validate_channel(self, name, values):
        if (self.instrumentation is None or name not in self.instrumentation["channels"]
                or not isinstance(values, (tuple, list)) or len(values) != len(self._points)
                or any(type(value) is not int or not -(2**53 - 1) <= value <= 2**53 - 1 for value in values)):
            raise ValueError("Expected a registered instrument with one integer measurement per approved point.")
        if name in self.instrumentation.get("stage_diagnostics", {}).get("channels", {}) and any(v not in (0, 1) for v in values):
            raise ValueError("Expected binary values for executed stage measurements.")
        return tuple(values)

    def measure(self, name, values):
        self.measure_channels({name: values})

    def measure_channels(self, updates):
        with self._lock:
            if updates.keys() & self.stage_group and updates.keys() != self.stage_group:
                raise ValueError("Measurements from an atomic diagnostic must be applied together.")
            if not updates or not updates.keys() <= dict(self.measurement_candidates()).keys():
                raise ValueError("Current evidence does not require this measurement.")
            measured = {name: self._validate_channel(name, values) for name, values in updates.items()}
            self._set_measurements({**self._measurements, **measured})

    def unmeasure(self, name):
        with self._lock:
            if name not in self._measurements:
                raise ValueError("The instrument has no recorded measurements.")
            removed = self.stage_group if name in self.stage_group else {name}
            self._set_measurements({key: values for key, values in self._measurements.items() if key not in removed})

    def _set_measurements(self, channels):
        restored = self._reconstruct(channels, self._discovery.evidence, self._discovery.revision + 1)
        self._discovery = restored
        self._measurements = channels
        self._point_indices = self._indices(channels)
        self._publish()

    def observe(self, identity, point, rejected, *, failure_code=None):
        with self._lock:
            self.validate_failure_code(rejected, failure_code)
            self._discovery.observe(identity, Evidence(point, rejected, failure_code=failure_code))
            self._publish()

    def plan(self, allowed=None, *, read_sources=None):
        with self._lock:
            if self.discover_request_condition:
                grid = self._condition_grid()
                check = (grid.next_query(self._discovery, read_sources, prioritize_contrasts=self.prioritize_condition_contrasts)
                         if grid is not None else None)
                return check if allowed is None or (check is not None and check.point in allowed) else None
            if self.require_complete_joint_grid:
                check = complete_grid_check(self._discovery, self._point_keys, self._joint_grid, read_sources,
                                            three_roles=self.three_role_joint_readout)
                return check if allowed is None or (check is not None and check.point in allowed) else None
            if (self.adaptive_joint_probes and allowed is None
                    and self._measurements.keys() == self._instrument_fields.keys()):
                inputs = [point[self.relation_projection.input_state] for point in self._points]
                applicable, check = adaptive_check(self._discovery, self._point_keys, inputs,
                                                  self._measurements, self.hypothesis_prior, read_sources)
                if applicable:
                    return check
            plan = self._discovery.plan(allowed)
            if (plan is not None or not self.confirm_instrument_roles
                    or self._measurements.keys() != self._instrument_fields.keys()
                    or len(self._discovery.survivors()) != 1):
                return plan
            candidates = confirmation_candidates(self._point_keys, self._measurements, self._discovery.evidence)
            available = ((point, name) for point, name in candidates if allowed is None or point in allowed)
            state = self.relation_projection.input_state
            return self._discovery.confirm(available, lambda anchor, point: self._points[anchor][state] != self._points[point][state])

    def agreed_outcome(self, point):
        with self._lock:
            value = int(self.agreements[point])
            return None if value < 0 else value

    def has_hypotheses(self):
        with self._lock:
            return bool(self._discovery.survivors())

    def fresh_projection(self, evidence, *, measurements=None):
        state = self.snapshot()
        state.update(revision=len(evidence), evidence=evidence)
        if self.instrumentation is not None:
            state["measured"] = {} if measurements is None else measurements
        return self.replay(state)

    def record(self, identity, check, rejected, *, failure_code=None, read_sources=None):
        with self._lock:
            self.validate_failure_code(rejected, failure_code)
            if check is not None and (check.confirmation or check.joint_hypothesis):
                if self.plan(read_sources=read_sources) != check:
                    raise ValueError("Intervention no longer matches the approved plan.")
                self._discovery.observe(identity, Evidence(check.point, rejected, "intervention", failure_code))
            else:
                self._discovery.record(identity, check, rejected, failure_code=failure_code)
            self._publish()

    def correct(self, identity, rejected, *, failure_code=None):
        with self._lock:
            self.validate_failure_code(rejected, failure_code)
            self._discovery.correct(identity, rejected, failure_code=failure_code)
            self._publish()

    def retract(self, identity):
        with self._lock:
            self._discovery.retract(identity)
            self._publish()

    def prewarm(self):
        with self._lock:
            if self._decoder_scores is None:
                self._decoder_scores = self.reader.decode_schema_outcomes()

    def clear_hypothesis_decoder_cache(self):
        self._decode_hypothesis.cache_clear()

    def evidence_for(self, identities):
        with self._lock:
            return self._discovery.evidence_for(identities)

    def snapshot(self):
        with self._lock:
            state = {"schema": "rtm/discovered-scope/1", "scope": self.scope, "schema_sha256": self.schema_digest,
                    "grid_sha256": self.grid_digest, "weights_sha256": self.reader.weights_digest,
                    "compound": self.compound,
                    "revision": self._discovery.revision,
                    "evidence": [[key, record.snapshot()] for key, record in self._discovery.evidence]}
            if self.instrumentation is not None:
                state.update(instrument_catalog_sha256=self._catalog_digest, measured=self._measurements.copy())
            if self.temporal_probes is not None:
                state["temporal_probe_points"] = list(self.temporal_probes)
            if self.bounded_forecast:
                state["bounded_forecast"] = True
            if self.allow_probe_paths:
                state["allow_probe_paths"] = True
            if self.confirm_instrument_roles:
                state["confirm_instrument_roles"] = True
            if self.bind_policy_version:
                state["bind_policy_version"] = True
            if self.require_versioned_measurements:
                state["require_versioned_measurements"] = True
            if self._execution_binding is not None:
                state["execution_grid_sha256"] = self._execution_binding
            if self.require_correction_receipts:
                state["require_correction_receipts"] = True
            if self.failure_codes is not None:
                state["failure_codes"] = list(self.failure_codes)
            if self.track_failure_transitions:
                state["track_failure_transitions"] = True
            if self.relation_projection is not None:
                state["relation_projection_sha256"] = self.relation_projection.digest
            if self._hypothesis_binding is not None:
                state["hypothesis_prior_sha256"] = self._hypothesis_binding
            if self.joint_hypothesis_readout:
                state["joint_hypothesis_readout"] = True
            if self.adaptive_joint_probes:
                state["adaptive_joint_probes"] = True
            if self.require_complete_joint_grid:
                state["require_complete_joint_grid"] = True
            if self.three_role_joint_readout:
                state["three_role_joint_readout"] = True
            if self.discover_request_condition:
                state["discover_request_condition"] = True
            if self.prioritize_condition_contrasts:
                state["prioritize_condition_contrasts"] = True
            if self.compound_request_conditions:
                state["compound_request_conditions"] = True
            if self.learned_memory_comparison:
                state["learned_memory_comparison"] = True
            if self._axis_memory is not None:
                state["learned_axis_memory_sha256"] = self._axis_memory.weights_digest
            if self.paired_revision is not None:
                state["paired_revision_sha256"] = self.paired_revision.plan
            return state

    def restore(self, snapshot):
        binding = self.snapshot()
        fields = ("schema", "scope", "schema_sha256", "grid_sha256", "weights_sha256", "compound")
        if (any(snapshot[key] != binding[key] for key in fields)
                or snapshot.get("bounded_forecast", False) is not self.bounded_forecast
                or snapshot.get("allow_probe_paths", False) is not self.allow_probe_paths
                or snapshot.get("confirm_instrument_roles", False) is not self.confirm_instrument_roles
                or snapshot.get("bind_policy_version", False) is not self.bind_policy_version
                or snapshot.get("require_versioned_measurements", False) is not self.require_versioned_measurements
                or snapshot.get("execution_grid_sha256") != self._execution_binding
                or snapshot.get("require_correction_receipts", False) is not self.require_correction_receipts
                or snapshot.get("failure_codes") != binding.get("failure_codes")
                or snapshot.get("track_failure_transitions", False) is not self.track_failure_transitions
                or snapshot.get("temporal_probe_points") != binding.get("temporal_probe_points")
                or snapshot.get("relation_projection_sha256") != binding.get("relation_projection_sha256")
                or snapshot.get("hypothesis_prior_sha256") != self._hypothesis_binding
                or snapshot.get("joint_hypothesis_readout", False) is not self.joint_hypothesis_readout
                or snapshot.get("adaptive_joint_probes", False) is not self.adaptive_joint_probes
                or snapshot.get("require_complete_joint_grid", False) is not self.require_complete_joint_grid
                or snapshot.get("three_role_joint_readout", False) is not self.three_role_joint_readout
                or snapshot.get("discover_request_condition", False) is not self.discover_request_condition
                or snapshot.get("prioritize_condition_contrasts", False) is not self.prioritize_condition_contrasts
                or snapshot.get("compound_request_conditions", False) is not self.compound_request_conditions
                or snapshot.get("learned_memory_comparison", False) is not self.learned_memory_comparison
                or snapshot.get("learned_axis_memory_sha256") != binding.get("learned_axis_memory_sha256")
                or snapshot.get("paired_revision_sha256") != binding.get("paired_revision_sha256")
                or snapshot.get("instrument_catalog_sha256") != self._catalog_digest):
            raise ValueError("Snapshot schema, evidence grid, scope and model weights must match.")
        channels = {name: self._validate_channel(name, values) for name, values in snapshot.get("measured", {}).items()}
        if channels.keys() & self.stage_group and not self.stage_group <= channels.keys():
            raise ValueError("A snapshot must contain all channels from an atomic stage diagnostic together.")
        evidence = [(identity, Evidence(**value)) for identity, value in snapshot["evidence"]]
        restored = self._reconstruct(channels, evidence, snapshot["revision"])
        with self._lock:
            self._discovery = restored
            self._measurements = channels
            self._point_indices = self._indices(channels)
            self._publish()

    def replay(self, snapshot):
        memory = SchemaRTM(self.reader, self.schema_digest, self._points, compound=self.compound, scope=self.scope,
                           instrumentation=self.instrumentation, temporal_probes=self.temporal_probes,
                           bounded_forecast=self.bounded_forecast, allow_probe_paths=self.allow_probe_paths,
                           relation_projection=self.relation_projection,
                           hypothesis_prior=self.hypothesis_prior, request_identities=self._request_identities,
                           confirm_instrument_roles=self.confirm_instrument_roles,
                           bind_policy_version=self.bind_policy_version,
                           require_versioned_measurements=self.require_versioned_measurements,
                           require_execution_receipts=self.require_execution_receipts,
                           require_correction_receipts=self.require_correction_receipts,
                           failure_codes=self.failure_codes,
                           track_failure_transitions=self.track_failure_transitions,
                           learned_memory_comparison=self.learned_memory_comparison,
                           axis_memory=self._axis_memory,
                           joint_hypothesis_readout=self.joint_hypothesis_readout,
                           adaptive_joint_probes=self.adaptive_joint_probes,
                           require_complete_joint_grid=self.require_complete_joint_grid,
                           three_role_joint_readout=self.three_role_joint_readout,
                           discover_request_condition=self.discover_request_condition,
                           condition_requests=self._condition_requests,
                           prioritize_condition_contrasts=self.prioritize_condition_contrasts,
                           compound_request_conditions=self.compound_request_conditions,
                           paired_revision=self.paired_revision,
                           _discovery_geometry=self._discovery_geometry, _condition_candidates=self._condition_candidates)
        memory.restore(snapshot)
        memory._decode_hypothesis = self._decode_hypothesis
        return memory

    def _structural_forecast_ready(self, read_sources):
        if self.discover_request_condition:
            return False
        if not self.require_complete_joint_grid:
            return True
        view = self._hypothesis_state(read_sources) if read_sources is not None else None
        return view is not None and len(view[1]) == 2

    def forecast(self, points, *, read_sources=None):
        with self._lock:
            if not self._structural_forecast_ready(read_sources):
                return self._discovery.revision, [None for _ in points]
            selected = [int(self.agreements[i]) if type(i) is int and 0 <= i < len(self.agreements) else -1 for i in points]
            if self._decoder_scores is None and any(value >= 0 for value in selected):
                self.prewarm()
            return self._discovery.revision, [None if value < 0 else self._decoder_scores[value] for value in selected]

    def forecast_measurement(self, point, instruments=None, *, read_sources=None):
        with self._lock:
            if not self._structural_forecast_ready(read_sources):
                return self._discovery.revision, None
            supplied = instruments or {}
            key = (tuple(sorted(point.items())), tuple(sorted(supplied.items())))
            index = self._point_indices.get(key)
            if index is None and self.bounded_forecast and supplied.keys() == self._measurements.keys():
                measured = {**point, **{self._instrument_fields[name]: value for name, value in supplied.items()}}
                agreed = self._discovery.forecast_new(measured)
                if agreed is not None:
                    self.prewarm()
                    return self._discovery.revision, self._decoder_scores[agreed]
            revision, (probability,) = self.forecast([index], read_sources=read_sources)
            return revision, probability

    def _relation_records(self, read_sources):
        evidence = self._discovery.evidence
        if not any(record.kind == "intervention" for _, record in evidence):
            return None
        witnesses = {}
        batch_size = 256
        for start in range(0, len(evidence), batch_size):
            batch = evidence[start:start + batch_size]
            sources = read_sources(tuple(identity for identity, _ in batch))
            for identity, record in batch:
                if identity not in sources:
                    return None
                distinct = witnesses.setdefault((record.point, record.rejected, record.kind), {})
                # Support checks distinguish a shared source from two independent sources.
                if len(distinct) < 2:
                    distinct.setdefault(sources[identity], identity)
        records = []
        for (index, rejected, kind), witnesses_by_source in witnesses.items():
            point = self._points[index]
            measured = {self._instrument_fields[name]: values[index] for name, values in self._measurements.items()}
            records.extend((identity, point, measured, rejected, kind, source)
                           for source, identity in witnesses_by_source.items())
        return records

    def _relation_rows(self, read_sources):
        records = self._relation_records(read_sources)
        if records is None:
            return None
        instruments = ()
        if self.relation_projection.automatic:
            instruments = select_relation_instruments([row[1:] for row in records], set(self._instrument_fields.values()),
                                                     self.relation_projection.automatic_count)
            if instruments is None:
                return None
        rows = []
        for identity, point, measured, rejected, kind, source in records:
            descriptor = self.relation_projection.descriptor({**point, **measured}, instruments)
            if descriptor is None:
                return None
            rows.append(Observation(identity, source, descriptor, rejected, kind))
        return rows, instruments

    def _relation_point(self, point, instruments, identity):
        supplied = instruments or {}
        if supplied.keys() != self._measurements.keys() or (not self.three_role_joint_readout and not self._discovery.survivors()):
            return None, None
        matches = [index for index, registered in enumerate(self._request_identities)
                   if identity == registered and point == self._points[index]
                   and all(self._measurements[name][index] == value for name, value in supplied.items())]
        if len(matches) != 1:
            return None, None
        measured = {self._instrument_fields[name]: value for name, value in supplied.items()}
        return matches[0], {**point, **measured}

    def _three_role_state(self, read_sources, roles):
        records = self._relation_records(read_sources)
        if records is None:
            return None
        grid = self._joint_grid
        instruments = tuple(self._instrument_fields[name] for name in roles)
        complete = {key: [] for key, history in grid.histories.items() if len(history) == 1 << len(grid.names)}
        for row in records:
            key = tuple(sorted(row[1].items()))
            if key in complete:
                complete[key].append(row[1:])
        capabilities = frozenset(dict(key)[self.relation_projection.capability] for key, rows in complete.items()
                                 if select_relation_instruments(rows, set(instruments), len(instruments)) == instruments)
        if not capabilities:
            return None
        return (), instruments, ThreeRoleBelief(grid.values, capabilities)

    def _hypothesis_state(self, read_sources):
        if self._hypothesis_view is None:
            roles = ()
            if self.require_complete_joint_grid:
                roles = self._joint_grid.complete_roles() if self._joint_grid is not None else ()
                if self.three_role_joint_readout and len(roles) == 3:
                    self._hypothesis_view = self._three_role_state(read_sources, roles)
                    return self._hypothesis_view
                if len(roles) != 2:
                    return None
            projection = self._relation_rows(read_sources)
            if projection is None:
                return None
            rows, selected = projection
            if roles and tuple(name[-1] for name in selected) != roles:
                return None
            belief = self.hypothesis_slots.restore(rows)
            if self.require_complete_joint_grid and belief is None:
                return None
            self._hypothesis_view = rows, selected, belief
        return self._hypothesis_view

    def _condition_grid(self):
        if self._request_grid is None and self._measurements.keys() == self._instrument_fields.keys():
            self._request_grid = RequestConditionGrid(self._points, self.relation_projection.input_state,
                                                      self._measurements, self._discovery.evidence, self._condition_requests,
                                                      candidates=self._condition_candidates)
        return self._request_grid

    def _joint_table_forecast(self, index, measured, selected, belief, roles):
        capability = measured[self.relation_projection.capability]
        if capability not in belief.capabilities:
            return None
        first, second, third = (measured[field] for field in selected)
        active = measured[self.relation_projection.input_state]
        masses, expected = belief.read_joint(first, second, third, active)
        descriptor = (*(int(index == capability) for index in range(CAPABILITIES)), *sorted((first, second)), active)
        probability = self._decode_hypothesis(descriptor, masses)
        if int(probability >= .5) != expected:
            return None
        observed = any(record.point == index for _, record in self._discovery.evidence)
        return {"status": "certified" if observed else "tentative", "probability": probability, "instruments": list(roles)}

    def _condition_forecast(self, index, measured, read_sources):
        grid = self._condition_grid()
        if grid is None or index not in grid.profiles:
            return None
        if self._condition_view is None:
            self._condition_view, _ = grid.qualify(read_sources)
        if self._condition_view is None:
            return None
        condition, masks, roles = self._condition_view
        side = condition.partitions[index]
        instruments = tuple(self._instrument_fields[name] for name in grid.names)
        belief = ThreeRoleBelief(masks[side], frozenset({measured[self.relation_projection.capability]}))
        result = self._joint_table_forecast(index, measured, instruments, belief, roles[side])
        if result is not None and condition.field is not None:
            result["request_condition"] = condition.expression()
        return result

    def hypothesis_forecast(self, point, instruments, identity, read_sources):
        with self._lock:
            index, measured = self._relation_point(point, instruments, identity)
            if measured is None:
                return None
            if self.discover_request_condition:
                return self._condition_forecast(index, measured, read_sources)
            state = self._hypothesis_state(read_sources)
            if state is None:
                return None
            rows, selected, belief = state
            if isinstance(belief, ThreeRoleBelief):
                return self._joint_table_forecast(index, measured, selected, belief, (instrument[-1] for instrument in selected))
            descriptor = self.relation_projection.descriptor(measured, selected)
            if descriptor is None or belief is None or not supported_relation(rows, descriptor):
                return None
            read = self.hypothesis_slots.read_joint if self.joint_hypothesis_readout else self.hypothesis_slots.read
            state, observed = read(belief, descriptor)
            if not any(record.point == index for _, record in self._discovery.evidence):
                observed = None
            decoder_input = descriptor
            if len(selected) == 2:
                a, b = sorted(descriptor[CAPABILITIES:CAPABILITIES + 2])
                decoder_input = (*descriptor[:CAPABILITIES], a, b, descriptor[-1])
            calibrated = self._decode_hypothesis(decoder_input, state)
            if observed is not None and int(calibrated >= .5) != observed:
                return None
            result = {"status": "tentative" if observed is None else "certified", "probability": calibrated}
            if len(selected) == 1:
                result["instrument"] = selected[0][-1]
            elif selected:
                result["instruments"] = [instrument[-1] for instrument in selected]
            return result

    def memory_comparison(self, point, instruments, identity, read_sources):
        with self._lock:
            reference = self.hypothesis_forecast(point, instruments, identity, read_sources)
            if reference is None or self.discover_request_condition:
                return None, reference
            rows, selected, belief = self._hypothesis_view
            if isinstance(belief, ThreeRoleBelief) or len(rows) > MAX_OBSERVATIONS:
                return None, reference
            if self._learned_view is None:
                self._learned_view = (self._axis_memory.project(rows) if self._axis_memory is not None
                                      else self.reader.restore_projected_memory(rows, self._discovery.revision))
            _, measured = self._relation_point(point, instruments, identity)
            descriptor = self.relation_projection.descriptor(measured, selected)
            if descriptor not in self._learned_probabilities:
                probability, = self.reader.predict_from_memory(self._learned_view, (descriptor,))
                if probability is not None and (not isfinite(probability) or not 0 <= probability <= 1):
                    raise ServiceError(503, "comparison_unavailable", "The learned memory returned an invalid probability.")
                self._learned_probabilities[descriptor] = probability
            probability = self._learned_probabilities[descriptor]
            learned = {"status": "predicted", "probability": probability} if probability is not None else None
            return learned, reference
