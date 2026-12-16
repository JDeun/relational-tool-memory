from concurrent.futures import Future
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, RLock
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
from safetensors.torch import save_file

from torch import nn

from rtm_model.hypothesis_slots import HypothesisSlots
from rtm_model.memory import Observation, RelationMemory
from rtm_model.qwen import HYPOTHESIS_KNOTS, PersistentRTM
from rtm_model.revision_evidence import APPROVAL, PARSER, RevisionEvidence, revision_read_identity, trace_values
from rtm_model.revision_memory import RevisionWeights
from rtm_model.schema_http import schema_app
from rtm_model.schema_journal import SchemaJournal
from rtm_model.schema_manifest import instrument_catalog, load_cases
from rtm_model.schema_memory import SchemaRTM
from rtm_model.schema_relation import RelationProjection, request_identity, select_relation_instruments, supported_relation
from rtm_model.tool_schema import ToolSchema
from rtm_service import ROOT
from rtm_service.__main__ import open_schema_journal
from rtm_service.adaptive_measurement import ADAPTIVE_STAGE_MEASUREMENT, collect_adaptive_measurement
from rtm_service.ledger import Ledger, ServiceError, canonical, safe_journal_mode, sqlite_connection, sqlite_transaction
from rtm_service.chat import CONTEXT_TOKENS, LocalChat
from rtm_service.shadow import (DISPATCH_COMPARISON, EXTERNAL_DISPATCH_COMPARISON, FALLBACK_COMPARISON,
                                HYPOTHESIS_COMPARISON, LEARNED_RECEIPT_COMPARISON, RECEIPT_DISPATCH_COMPARISON, VERSIONED_COMPARISON,
                                ShadowCapture, ShadowWriter, export, stamp)
from rtm_service.versioned_execution import (
    STAGE_MEASUREMENT, ToolProtocolError, collect_versioned_measurement, execute_versioned, recover_executed_stage,
    recover_stage_transitions, recover_versioned, stage_measurement_value, stage_signature_payload,
)
from rtm_service.workflow_summary import WorkflowContract, owned_integer


class FakeReader(nn.Module):
    scope = "reader"
    weights_digest = "fixture"

    def decode_schema_outcomes(self):
        return 0.1, 0.9

    def prepare_instrument_ranking(self, ledger, purpose, descriptions):
        return sorted(range(len(descriptions)), key=lambda index: descriptions[index] != "limit")


class PairedRevisionEvidence(TestCase):
    def test_prefix_execution_mode_preserves_the_evidence_plan(self):
        weights = RevisionWeights.load(ROOT / "research/models/rtm-paired-revision.safetensors")
        profiles = tuple(str(point) * 64 for point in range(4))
        settings = {"points": [0, 1, 2, 3], "providers": {"provider": "a" * 64}, "weights_sha256": weights.digest}
        full = RevisionEvidence("scope", "b" * 64, profiles, settings, weights)
        cached = RevisionEvidence("scope", "b" * 64, profiles, settings | {"reuse_prefix": True}, weights)
        self.assertFalse(full.reuse_prefix)
        self.assertTrue(cached.reuse_prefix)
        self.assertEqual(cached.plan, full.plan)

    def test_signed_current_read_binds_the_instance_nonce_and_excludes_target(self):
        signer = Ed25519PrivateKey.generate()
        key = signer.public_key().public_bytes_raw().hex()
        plan, instance = "a" * 64, "b" * 64

        def packet(parser_profile):
            steps = (*APPROVAL, "dispatch", PARSER[parser_profile])
            bits = (1, 0, 1, 0, 0, 1)
            receipt = {"attempt": "c" * 64, "scope": "schema", "policy_version": "v2", "status": "completed", "outcome": 0,
                       "request_sha256": revision_read_identity(plan, "v2", instance, "forecast", 0, 0)}
            reading = {"point": 0, "receipt": receipt, "policy_instance_sha256": instance,
                       "executed_steps": list(steps), "executed_transitions": [
                           [step, before, after] for step, before, after in zip(steps, (0, *bits[:-1]), bits, strict=True)]}
            return reading | {"signature": signer.sign(stage_signature_payload(reading, plan)).hex()}

        self.assertEqual(trace_values(packet(2), "schema", plan, key, "v2", instance, "forecast", 0, 0),
                         (5, 0, (4, 4), "c" * 64))
        for bad, nonce, active_instance in ((packet(0), "forecast", instance), (packet(2), "another", instance),
                                            (packet(2), "forecast", "d" * 64)):
            with self.assertRaises(ToolProtocolError):
                trace_values(bad, "schema", plan, key, "v2", active_instance, nonce, 0, 0)

    def test_packaged_weights_keep_the_witness_and_target_axes(self):
        memory = RevisionWeights.load(ROOT / "research/models/rtm-paired-revision.safetensors")
        prior = memory.posterior([(15, (1, 2), (1, 2))] * 8)
        bands = memory.relations(prior, 15, 1, 2, ((0, 0), (2, 2)))
        self.assertEqual(tuple(bands.shape), (3, 16))
        self.assertTrue((bands.sum(-1) - 1).abs().max().item() < 1e-12)
        self.assertTrue((bands[:, :4] == 0).all().item() and (bands[:, 8:12] == 0).all().item())
        self.assertTrue((bands[:, 1::2].sum(-1) > 0).all().item())


class VersionedToolExecution(TestCase):
    def setUp(self):
        self.attempt = "a" * 64
        self.query = {"payload": {"quantity": 2}, "context": {}, "schema_sha256": "b" * 64}

    def snapshot(self, request):
        request["payload"]["quantity"] = 99
        return {"policy_version": "policy-7", "measurements": {"limit": 1}}

    def forecast(self, envelope):
        self.assertEqual(envelope["forecast"], {**self.query, "measurements": {"limit": 1}})
        return {"attempt": envelope["attempt"], "policy_version": envelope["policy_version"], "revision": 8,
                "status": "tentative", "probability": 0.9}

    def test_publishes_forecast_only_with_confirmed_execution_in_the_same_version(self):
        def execute(query, version, attempt):
            self.assertEqual(query, self.query)
            self.assertEqual((version, attempt), ("policy-7", self.attempt))
            return {"status": "completed", "attempt": attempt, "policy_version": version, "outcome": 1}

        output = execute_versioned(self.query, self.attempt, snapshot=self.snapshot, forecast=self.forecast, execute=execute)
        self.assertEqual(output["forecast"]["probability"], 0.9)
        self.assertEqual(output["outcome"], 1)
        self.assertEqual(self.query["payload"]["quantity"], 2)

    def test_definite_conflict_omits_prediction_and_execution_outcome(self):
        def changed(query, version, attempt):
            return {"status": "policy_changed", "attempt": attempt, "policy_version": "policy-9"}

        output = execute_versioned(self.query, self.attempt, snapshot=self.snapshot, forecast=self.forecast, execute=changed)
        self.assertEqual(output, {"status": "policy_changed", "attempt": self.attempt, "policy_version": "policy-9"})

    def test_missing_or_mismatched_evidence_never_retries(self):
        calls = []

        def bad_execute(query, version, attempt):
            calls.append(attempt)
            return {"status": "completed", "attempt": attempt, "policy_version": "policy-9", "outcome": 1}

        with self.assertRaisesRegex(ToolProtocolError, "did not confirm execution"):
            execute_versioned(self.query, self.attempt, snapshot=self.snapshot, forecast=self.forecast, execute=bad_execute)
        self.assertEqual(calls, [self.attempt])

        def ambiguous(query, version, attempt):
            calls.append(attempt)
            raise TimeoutError("reply lost")

        with self.assertRaisesRegex(TimeoutError, "reply lost"):
            execute_versioned(self.query, self.attempt, snapshot=self.snapshot, forecast=self.forecast, execute=ambiguous)
        self.assertEqual(calls, [self.attempt, self.attempt])

        def wrong_forecast(envelope):
            return {**self.forecast(envelope), "attempt": "d" * 64}

        with self.assertRaisesRegex(ToolProtocolError, "not tied to this attempt"):
            execute_versioned(self.query, self.attempt, snapshot=self.snapshot, forecast=wrong_forecast, execute=bad_execute)
        self.assertEqual(len(calls), 2)

    def test_recovery_only_reads_provider_evidence_and_verifies_its_policy_version(self):
        self.assertEqual(recover_versioned(self.attempt, "policy-7", lookup=lambda attempt: None),
                         {"attempt": self.attempt, "status": "unverified"})
        completed = {"attempt": self.attempt, "status": "completed", "policy_version": "policy-7", "outcome": 1}
        self.assertEqual(recover_versioned(self.attempt, "policy-7", lookup=lambda attempt: completed), completed)
        with self.assertRaisesRegex(ToolProtocolError, "did not confirm execution"):
            recover_versioned(self.attempt, "policy-9", lookup=lambda attempt: completed)

    def test_receipt_uses_actual_request_and_scope_on_execution_and_recovery(self):
        receipt = {"attempt": self.attempt, "policy_version": "policy-7", "status": "completed", "outcome": 1,
                   "scope": "quota", "request_sha256": request_identity(self.query["payload"], self.query["context"])}
        output = execute_versioned(self.query, self.attempt, snapshot=self.snapshot, forecast=self.forecast,
                                   execute=lambda *_: receipt, evidence_scope="quota")
        self.assertEqual(output["request_sha256"], receipt["request_sha256"])
        self.assertEqual(recover_versioned(self.attempt, "policy-7", lookup=lambda _: receipt, query=self.query,
                                           evidence_scope="quota"), receipt)
        for unbound in ({**receipt, "scope": "different"}, {**receipt, "request_sha256": "0"*64}):
            with self.assertRaisesRegex(ToolProtocolError, "did not confirm execution of this request"):
                recover_versioned(self.attempt, "policy-7", lookup=lambda _: unbound, query=self.query, evidence_scope="quota")

    def test_measurement_collection_checks_each_point_and_discards_partial_versions(self):
        plan = {"instrument": "limit", "point_count": 3, "plan_sha256": "b"*64, "sample_format": "versioned"}
        ticket = {"revision": 2, "policy_version": "policy-7", "plan": plan}
        calls = []

        def reading(instrument, point):
            self.assertEqual(instrument, "limit")
            return {"point": point, "policy_version": "policy-7", "value": point+1}

        def changed_read(instrument, point):
            calls.append(point)
            value = reading(instrument, point)
            return {**value, "policy_version": "policy-9"} if point else value

        self.assertEqual(collect_versioned_measurement(ticket, read=changed_read),
                         {"status": "policy_changed", "policy_version": "policy-9"})
        self.assertEqual(calls, [0, 1])
        result = collect_versioned_measurement(ticket, read=reading)
        self.assertEqual(result, {"status": "completed", "instrument": "limit", "plan_sha256": "b"*64,
                                  "policy_version": "policy-7", "readings": [reading("limit", i) for i in range(3)]})
        with self.assertRaisesRegex(ToolProtocolError, "did not confirm the point"):
            collect_versioned_measurement(ticket, read=lambda name, point: reading(name, point+1))

    def test_measurement_aborts_when_provider_executes_no_reading_in_the_requested_version(self):
        plan = {"instrument": "limit", "point_count": 3, "plan_sha256": "b" * 64, "sample_format": "versioned"}
        ticket = {"revision": 2, "policy_version": "policy-7", "plan": plan}
        conflict = {"point": 1, "policy_version": "policy-9", "status": "policy_changed"}
        points = []

        def read(name, point):
            points.append(point)
            return {"point": 0, "policy_version": "policy-7", "value": 3} if point == 0 else conflict

        self.assertEqual(collect_versioned_measurement(ticket, read=read),
                         {"status": "policy_changed", "policy_version": "policy-9"})
        self.assertEqual(points, [0, 1])
        for invalid in ({**conflict, "point": 2}, {**conflict, "point": 0, "policy_version": "policy-7"}):
            with self.assertRaises(ToolProtocolError):
                collect_versioned_measurement(ticket, read=lambda *_: invalid)

    def test_stage_reading_verifies_success_scope_and_unique_stages(self):
        receipt = {"status": "completed", "attempt": self.attempt, "policy_version": "policy-7", "outcome": 0,
                   "scope": "quota", "request_sha256": request_identity(self.query["payload"], self.query["context"])}

        def recover(packet, scope="quota"):
            return recover_executed_stage(self.attempt, "policy-7", 2, "limit", lookup=lambda _: packet,
                                          query=self.query, evidence_scope=scope)

        valid = {"receipt": receipt, "executed_steps": ["limit"]}
        self.assertEqual(recover(valid), {"point": 2, "policy_version": "policy-7", "value": 1})
        self.assertEqual(recover({**valid, "executed_steps": []}), {"point": 2, "policy_version": "policy-7", "value": 0})
        for invalid in (None, {**valid, "executed_steps": ["limit", "limit"]}, {**valid, "executed_steps": [None]},
                        {**valid, "receipt": {**receipt, "outcome": 1}},
                        {**valid, "receipt": {**receipt, "policy_version": "old"}}):
            with self.assertRaises(ToolProtocolError):
                recover(invalid)
        with self.assertRaises(ToolProtocolError):
            recover(valid, scope="another")

    def test_transition_recovery_projects_only_an_executed_stage_in_the_bound_request(self):
        identity = request_identity(self.query["payload"], self.query["context"])
        receipt = {"status": "completed", "attempt": self.attempt, "policy_version": "policy-7", "outcome": 0,
                   "scope": "quota", "request_sha256": identity}
        packet = {"receipt": receipt, "executed_steps": ["start", "limit"],
                  "executed_transitions": [["start", 0, 1], ["limit", 1, 1]]}
        reading = recover_stage_transitions(self.attempt, "policy-7", 0, lookup=lambda _: packet, query=self.query,
                                            evidence_scope="quota")
        for projection, expected in (("before", 1), ("after", 1), ("changed", 0)):
            self.assertEqual(stage_measurement_value(reading, 0, "policy-7", scope="quota", request_sha256=identity,
                                                     settings={"stage": "limit", "projection": projection}), expected)
        with self.assertRaises(ToolProtocolError):
            stage_measurement_value(reading, 0, "policy-7", scope="quota", request_sha256=identity,
                                    settings={"stage": "other", "projection": "after"})
        with self.assertRaises(ToolProtocolError):
            recover_stage_transitions("c" * 64, "policy-7", 0, lookup=lambda _: packet, query=self.query, evidence_scope="quota")
        plan = {"instrument": "limit", "point_count": 2, "plan_sha256": "b" * 64, "sample_format": STAGE_MEASUREMENT}
        ticket = {"revision": 3, "plan": plan, "policy_version": "policy-7"}
        result = collect_versioned_measurement(ticket, read=lambda _, point: {**reading, "point": point})
        self.assertEqual([item["point"] for item in result["stage_readings"]], [0, 1])
        result["stage_readings"][0]["executed_transitions"][0][2] = 0
        self.assertEqual(reading["executed_transitions"][0][2], 1)
        packet["executed_transitions"].reverse()
        with self.assertRaises(ToolProtocolError):
            recover_stage_transitions(self.attempt, "policy-7", 0, lookup=lambda _: packet, query=self.query, evidence_scope="quota")

    def test_adaptive_read_authenticates_first_call_and_discards_partial_results(self):
        signer = Ed25519PrivateKey.generate()
        stages = ("high", "low", "current", "witness")
        high, low, current, witness = ({"stage": name, "projection": "after"} for name in stages)
        spec = {"route_bits": [high, low], "current": current, "witness": witness,
                "witness_requests": ["a" * 64], "challenge_requests": [[char * 64 for char in "bcdef"]]}
        plan = {"sample_format": ADAPTIVE_STAGE_MEASUREMENT, "point_count": 1, "instrument": "sample",
                "plan_sha256": "9" * 64, "signing_public_key": signer.public_key().public_bytes_raw().hex(),
                "adaptive_route": spec}
        ticket = {"revision": 4, "plan": plan, "policy_version": "policy-1"}

        def reading(identity, attempt, binding, steps, states, *, instance=None):
            result = {"point": 0, "receipt": {"scope": "quota", "attempt": attempt, "policy_version": "policy-1",
                                                "status": "completed", "outcome": 0, "request_sha256": identity},
                      "executed_steps": list(steps),
                      "executed_transitions": [[name, before, after]
                                               for name, before, after in zip(steps, states[:-1], states[1:], strict=True)]}
            if instance is not None:
                result["policy_instance_sha256"] = instance
            return {**result, "signature": signer.sign(stage_signature_payload(result, binding)).hex()}

        instance_cases = {"sameInstance", "missingFirstInstance", "missingSecondInstance", "differentInstance", "tamperedInstance"}
        cases = ("valid", "invalidFirst", "policyChanged", "duplicateAttempt", "sameInstance", "missingFirstInstance",
                 "missingSecondInstance", "differentInstance", "tamperedInstance")
        for case in cases:
            enabled = case in instance_cases
            spec["require_same_policy_instance"] = enabled
            called = []

            def read(action, _, binding):
                called.append(action)
                if action == "witness":
                    instance = "2" * 64 if enabled and case != "missingFirstInstance" else None
                    result = reading("a" * 64, "0" * 64, binding, stages, (0, 1, 0, 1, 1), instance=instance)
                    if case == "invalidFirst":
                        result["executed_transitions"][-1][2] = 0
                    return result
                if case == "policyChanged":
                    return {"point": 0, "policy_version": "policy-2", "status": "policy_changed"}
                instance = ("3" if case == "differentInstance" else "2") * 64 if enabled and case != "missingSecondInstance" else None
                result = reading("e" * 64, ("0" if case == "duplicateAttempt" else "1") * 64, binding,
                                 ("result",), (0, 1), instance=instance)
                if case == "tamperedInstance":
                    result["policy_instance_sha256"] = "3" * 64
                return result

            with self.subTest(case=case):
                if case not in ("valid", "policyChanged", "sameInstance"):
                    with self.assertRaises(ToolProtocolError):
                        collect_adaptive_measurement(ticket, scope="quota", read=read)
                else:
                    packet = collect_adaptive_measurement(ticket, scope="quota", read=read)
                    if case == "policyChanged":
                        self.assertEqual(packet, {"policy_version": "policy-2", "status": "policy_changed"})
                    else:
                        self.assertEqual(len(packet["adaptive_readings"]), 1)
                expected = ["witness"] if case in ("invalidFirst", "missingFirstInstance") else ["witness", "lane-2"]
                self.assertEqual(called, expected)


class VersionedForecastRoute(IsolatedAsyncioTestCase):
    async def test_receipt_capture_keeps_the_learned_forecast_in_shadow(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        schema = ToolSchema({"type": "object"})
        payload = {"kind": 0, "bad": 1, "context_bit": 0}
        point = schema.measure(payload, context={})
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "first"], ["value", "request", "context_bit"]]})
        options = {"scope": "approved", "instrumentation": {"purpose": "validate", "channels": {"first": "limit"}},
                   "relation_projection": projection,
                   "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25},
                   "request_identities": [request_identity(payload, {})], "bind_policy_version": True,
                   "require_execution_receipts": True, "learned_memory_comparison": True}
        memory = SchemaRTM(FakeReader(), schema.digest, [point], **options)
        cases = {"approved": (schema, memory)}
        ledger_path = root / "ledger.sqlite3"
        journal = SchemaJournal(Ledger(ledger_path), cases)
        meta = {"capture": "a"*64, "reference_sha256": "b"*64, "release_commit": "c"*40,
                "source_kind": "fixture", "timeout_ms": 1000, "scopes": ["approved"],
                "comparison": LEARNED_RECEIPT_COMPARISON}
        database = root / "capture.sqlite3"
        capture = ShadowCapture(database, meta, b"k"*32)

        def app_for(active_journal, active_capture, active_cases=cases):
            return schema_app(active_cases, b"v"*32, prewarm=False, journal=active_journal, executor_token=b"e"*32,
                              versioned_scopes=active_cases, shadow=active_capture, shadow_tokens=(b"p"*32, b"o"*32))

        predictor, observer, executor = ({"Authorization": "Bearer " + token*32} for token in "poe")
        route = "/v2/schema-memories/approved/shadow-"
        query = {"event": "d"*64, "policy_version": "current-policy",
                 "forecast": {"payload": payload, "context": {}, "schema_sha256": schema.digest}}
        grant = {"event": query["event"], "policy_version": query["policy_version"]}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_for(journal, capture)), base_url="http://test") as client:
            self.assertEqual((await client.post(route + "forecast", headers=observer, json=query)).status_code, 401)
            self.assertEqual((await client.post(route + "forecast", headers=executor, json=query)).status_code, 401)
            learned, reference = {"status": "predicted", "probability": .3}, {"status": "tentative", "probability": .4}
            with patch.object(journal, "memory_comparison", return_value=(7, learned, reference)) as evaluated:
                initial = await client.post(route + "forecast", headers=predictor, json=query)
                self.assertEqual(initial.status_code, 200)
            evaluated.assert_called_once_with("approved", point, {}, request_identity(payload, {}), policy_version="current-policy")
            sealed = initial.json()
            self.assertEqual((sealed["probability"], sealed["reference_probability"], sealed["revision"]), (.3, .4, 7))
            self.assertEqual(sealed["decision"], {"attempt": query["event"], "policy_version": query["policy_version"],
                                                  "revision": 7, "status": "tentative", "probability": .4})
            self.assertEqual((await client.post(route + "dispatch", headers=predictor, json=grant)).status_code, 401)
            accepted = await client.post(route + "dispatch", headers=executor, json=grant)
            self.assertEqual((accepted.status_code, accepted.json()), (201, {"granted": True}))
            receipt = {"scope": "approved", "attempt": query["event"], "policy_version": query["policy_version"],
                       "status": "completed", "outcome": 1, "request_sha256": request_identity(payload, {})}
            report = {**grant, "status": "completed", "outcome": 1, "receipt": receipt,
                      "outcome_at": stamp(datetime.now(timezone.utc))}
            swapped = {**report, "receipt": {**receipt, "request_sha256": "e"*64}}
            self.assertEqual((await client.post(route + "outcome", headers=observer, json=swapped)).status_code, 409)
            self.assertEqual((await client.post(route + "outcome", headers=observer, json=report)).status_code, 201)
        view = capture.execution_view("approved", query["event"])
        self.assertEqual((view["forecast_status"], view["probability"], view["outcome"]), ("tentative", .4, 1))

        reopened = ShadowCapture(database, meta, b"k"*32)
        restored = SchemaJournal(Ledger(ledger_path), cases, create=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_for(restored, reopened)), base_url="http://test") as client:
            self.assertEqual((await client.post(route + "forecast", headers=predictor, json=query)).json(), {**sealed, "replayed": True})
            again = await client.post(route + "dispatch", headers=executor, json=grant)
            self.assertEqual((again.status_code, again.json()), (200, {"granted": False}))
            with patch.object(restored, "memory_comparison", return_value=(8, None, reference)):
                reply = (await client.post(route + "forecast", headers=predictor, json={**query, "event": "f"*64})).json()
            self.assertEqual(reply["status"], "abstained")
            self.assertEqual((reply["decision"]["probability"], reply["revision"]), (.4, 8))

        changed_reader = FakeReader()
        changed_reader.weights_digest = "changed"
        changed = {"approved": (schema, SchemaRTM(changed_reader, schema.digest, [point], **options))}
        other = SchemaJournal(Ledger(root / "other.sqlite3"), changed)
        with self.assertRaisesRegex(ValueError, "binding changed"):
            app_for(other, reopened, changed)
        traces = root / "retained.jsonl"
        export(database, traces)
        raw = traces.read_text()
        header, completed, abstained = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(header["comparison"], LEARNED_RECEIPT_COMPARISON)
        self.assertIs(completed["execution"]["receipt_verified"], True)
        self.assertEqual(completed["pair"], {"candidate_status": "predicted", "reference_status": "tentative", "revision": 7})
        self.assertEqual(abstained["pair"]["revision"], 8)
        for private in (query["event"], query["policy_version"], receipt["request_sha256"], "context_bit"):
            self.assertNotIn(private, raw)

    async def test_learned_comparison_requires_executor_and_an_opted_in_scope(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        schema = ToolSchema({"type": "object"})
        payload = {"kind": 0, "bad": 1, "context_bit": 0}
        point = schema.measure(payload, context={})
        instrument = {"purpose": "validate", "channels": {"first": "limit", "second": "mode"}}
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "first"], ["value", "request", "context_bit"]]})
        options = {"instrumentation": instrument, "relation_projection": projection,
                   "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25},
                   "request_identities": [request_identity(payload, {})], "bind_policy_version": True,
                   "require_execution_receipts": True}
        cases = {name: (schema, SchemaRTM(FakeReader(), schema.digest, [point], scope=name,
                                         learned_memory_comparison=enabled, **options))
                 for name, enabled in (("enabled", True), ("disabled", False))}
        journal = SchemaJournal(Ledger(root / "state.sqlite3"), cases)
        app = schema_app(cases, b"v"*32, prewarm=False, journal=journal, executor_token=b"e"*32, versioned_scopes=cases)
        reader, writer = ({"Authorization": "Bearer " + token * 32} for token in ("v", "e"))
        query = {"attempt": "a"*64, "policy_version": "policy-7",
                 "forecast": {"payload": payload, "context": {}, "schema_sha256": schema.digest}}
        route = "/v2/schema-memories/enabled/learned-memory-comparison"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            self.assertEqual((await client.post(route, headers=reader, json=query)).status_code, 401)
            self.assertEqual((await client.post(route.replace("/enabled/", "/disabled/"), headers=writer, json=query)).status_code,
                             404)
            valid = await client.post(route, headers=writer, json=query)
            self.assertEqual(valid.json(), {"attempt": query["attempt"], "policy_version": "policy-7", "revision": 0,
                                            "learned": {"status": "abstained"}, "reference": {"status": "abstained"}})
            learned = {"status": "predicted", "probability": .3}
            reference = {"status": "tentative", "probability": .4}
            with patch.object(journal, "memory_comparison", return_value=(7, learned, reference)) as paired:
                valid = await client.post(route, headers=writer, json=query)
            self.assertEqual(valid.json(), {"attempt": query["attempt"], "policy_version": "policy-7", "revision": 7,
                                            "learned": learned, "reference": reference})
            paired.assert_called_once_with("enabled", point, {}, request_identity(payload, {}), policy_version="policy-7")

    async def test_opted_in_structural_scope_binds_the_existing_forecast(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        schema = ToolSchema({"type": "object"}, optional_integer_paths=[["quantity"]])
        payload = {"quantity": 2}
        point = schema.measure(payload, context={})
        memory = SchemaRTM(FakeReader(), schema.digest, [point], scope="approved")
        cases = {"approved": (schema, memory)}
        journal = SchemaJournal(Ledger(root / "state.sqlite3"), cases)
        app = schema_app(cases, b"v"*32, prewarm=False, journal=journal, executor_token=b"e"*32, versioned_scopes=("approved",))
        route = "/v2/schema-memories/approved/versioned-forecast"
        forecast = {"payload": payload, "context": {}, "schema_sha256": schema.digest}
        request = {"attempt": "a"*64, "policy_version": "policy-7", "forecast": forecast}
        writer = {"Authorization": "Bearer " + "e"*32}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            result = await client.post(route, headers=writer, json=request)
            self.assertEqual(result.json(), {"attempt": "a"*64, "policy_version": "policy-7", "revision": 0,
                                             "status": "abstained"})
            with patch.object(journal, "paired_forecast", side_effect=AssertionError("Unexpected learned branch")):
                event = {"event_id": "observed", "expected_revision": 0, "schema_sha256": schema.digest,
                         "type": "observe", "source": "source", "point": 0, "rejected": 1}
                self.assertEqual((await client.post("/v2/schema-memories/approved/events", headers=writer,
                                                    json=event)).status_code, 201)
                result = await client.post(route, headers=writer, json=request)
                self.assertEqual(result.json(), {"attempt": "a"*64, "policy_version": "policy-7", "revision": 1,
                                                 "status": "predicted", "probability": 0.9})

    async def test_executor_scope_controls_and_existing_reader_path(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        schema = ToolSchema({"type": "object"})
        payload = {"kind": 0, "bad": 1, "override": 0}
        point = schema.measure(payload, context={})
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "*"], ["value", "request", "override"]]})
        cases = {name: (schema, SchemaRTM(FakeReader(), schema.digest, [point], scope=name,
                                          instrumentation={"purpose": "check", "channels": {"one": "first", "two": "second"}},
                                          relation_projection=projection,
                                          hypothesis_prior={"one-context": .25, "conjunction": .50, "exclusive": .25},
                                          request_identities=[request_identity(payload, {})]))
                 for name in ("approved", "other")}
        journal = SchemaJournal(Ledger(root / "state.sqlite3"), cases)
        app = schema_app(cases, b"v"*32, prewarm=False, journal=journal, executor_token=b"e"*32, versioned_scopes=("approved",))
        prefix = "/v2/schema-memories"
        request = {"payload": payload, "context": {}, "schema_sha256": schema.digest}
        envelope = {"attempt": "a"*64, "policy_version": "policy-7", "forecast": request}
        writer = {"Authorization": "Bearer " + "e"*32}
        viewer = {"Authorization": "Bearer " + "v"*32}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            route = f"{prefix}/approved/versioned-forecast"
            self.assertEqual((await client.post(route, headers=viewer, json=envelope)).status_code, 401)
            self.assertEqual((await client.post(f"{prefix}/other/versioned-forecast", headers=writer, json=envelope)).status_code, 404)
            self.assertEqual((await client.post(route, headers=writer, json={**envelope, "policy_version": ""})).status_code, 422)
            response = await client.post(f"{prefix}/approved/forecast", headers=viewer, json=request)
            self.assertEqual(response.json(), {"status": "abstained", "revision": 0})
            with patch.object(journal, "paired_forecast",
                              return_value=(0, {"status": "tentative", "probability": 0.9}, None)) as paired:
                predicted = await client.post(route, headers=writer, json=envelope)
                paired.assert_called_once_with("approved", point, {}, request_identity(payload, {}), fallback_only=True,
                                               policy_version="policy-7")
            self.assertEqual(predicted.json(), {"attempt": "a"*64, "policy_version": "policy-7", "revision": 0,
                                               "status": "tentative", "probability": 0.9})

    async def test_policy_bound_scope_requires_versioned_capture_and_preserves_epochs_on_reopen(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        schema = ToolSchema({"type": "integer"})
        point = schema.measure(2, context={})
        memory = SchemaRTM(FakeReader(), schema.digest, [point], scope="approved", bind_policy_version=True)
        cases = {"approved": (schema, memory)}
        path = root / "ledger.sqlite3"
        journal = SchemaJournal(Ledger(path), cases)
        settings = {"prewarm": False, "journal": journal, "executor_token": b"e"*32}
        with self.assertRaisesRegex(ValueError, "approved versioned journal scope"):
            schema_app(cases, b"r"*32, **settings)
        settings["versioned_scopes"] = ["approved"]
        metadata = {"capture": "a"*64, "reference_sha256": "b"*64, "release_commit": "c"*40,
                    "source_kind": "fixture", "timeout_ms": 1000, "scopes": ["approved"]}
        shadow = ShadowCapture(root / "shadow.sqlite3", metadata, b"k"*32)
        with self.assertRaisesRegex(ValueError, "requires a policy-version capture"):
            schema_app(cases, b"r"*32, **settings, shadow=shadow, shadow_tokens=(b"p"*32, b"o"*32))
        app = schema_app(cases, b"r"*32, **settings)
        writer = {"Authorization": "Bearer " + "e"*32}
        reader = {"Authorization": "Bearer " + "r"*32}
        prefix = "/v2/schema-memories/approved"
        forecast = {"payload": 2, "context": {}, "schema_sha256": schema.digest}
        common = {"schema_sha256": schema.digest, "source": "fixture"}
        first = {**common, "type": "policy_epoch", "policy_version": "first", "event_id": "first", "expected_revision": 0}
        old = {**common, "type": "observe", "policy_version": "first", "point": 0, "rejected": 0,
               "event_id": "observed", "expected_revision": 1}
        second = {**first, "event_id": "second", "expected_revision": 2, "policy_version": "second"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def post(entry, headers=writer):
                return await client.post(f"{prefix}/events", headers=headers, json=entry)

            async def predict(version):
                return (await client.post(f"{prefix}/versioned-forecast", headers=writer,
                    json={"attempt": "e"*64, "policy_version": version, "forecast": forecast})).json()

            self.assertEqual((await post(first, reader)).status_code, 401)
            self.assertEqual((await post(first)).status_code, 201)
            self.assertEqual((await post({key: value for key, value in old.items() if key != "policy_version"})).status_code, 409)
            self.assertEqual((await post(old)).status_code, 201)
            self.assertEqual((await predict("first"))["probability"], .1)
            self.assertEqual((await predict("second"))["status"], "abstained")
            hypothesis_route = f"{prefix}/hypothesis-forecast"
            versioned = {**forecast, "policy_version": "first"}
            self.assertEqual((await client.post(hypothesis_route, headers=reader, json=versioned)).status_code, 401)
            self.assertEqual((await client.post(hypothesis_route, headers=writer,
                                                json={**versioned, "policy_version": None})).status_code, 422)
            with patch.object(journal, "hypothesis_forecast", return_value=(2, {"status": "certified", "probability": .1})) as learned:
                self.assertEqual((await client.post(hypothesis_route, headers=writer, json=versioned)).json(),
                                 {"status": "certified", "revision": 2, "probability": .1})
                learned.assert_called_once_with("approved", point, {}, request_identity(2, {}), policy_version="first")
            self.assertEqual((await client.post(f"{prefix}/forecast", headers=reader, json=forecast)).json(),
                             {"status": "abstained", "revision": 2})
            self.assertEqual((await post(second)).status_code, 201)
            self.assertEqual((await post({**old, "event_id": "late", "expected_revision": 3})).status_code, 409)
            self.assertEqual((await post({**first, "event_id": "reused", "expected_revision": 3})).json()["error"],
                             "policy_version_reused")
            self.assertEqual((await post(old)).json(), {"revision": 2, "replayed": True})
            self.assertEqual((await predict("first"))["status"], "abstained")
            self.assertEqual((await post({**old, "event_id": "learned", "policy_version": "second", "rejected": 1,
                                          "expected_revision": 3})).status_code, 201)
        restarted = SchemaJournal(Ledger(path), cases, create=False)
        self.assertEqual(restarted.forecast("approved", point, policy_version="second"), (4, .9))
        self.assertEqual(restarted.forecast("approved", point, policy_version="first"), (4, None))
        self.assertEqual(restarted.audit(), {"approved": 4})


class LearnedRelationProvenance(TestCase):
    def test_three_candidates_discover_two_roles_and_abstain_for_one(self):
        class Reader(FakeReader):
            def decode_joint_hypothesis_forecast(self, descriptor, masses):
                return sum(masses[1::2])

        points = [{("kind",): 0, ("bad",): 1}] * 8
        names = ("dispatch", "limit", "window")
        measurements = {name: [(point >> bit) & 1 for point in range(8)]
                        for bit, name in enumerate(reversed(names))}
        identities = [f"{point:064x}" for point in range(8)]
        projection = RelationProjection.load({"capability": ["kind"], "input": ["bad"],
                                              "contexts": [["instrument", "*"], ["instrument", "*"]]})
        options = {"compound": True, "relation_projection": projection,
                   "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25},
                   "request_identities": identities, "instrumentation": {"purpose": "check",
                   "channels": dict.fromkeys(names, "read input condition")}, "bind_policy_version": True,
                   "require_execution_receipts": True, "require_versioned_measurements": True,
                   "joint_hypothesis_readout": True, "adaptive_joint_probes": True}

        def read_sources(identities):
            return {identity: identity for identity in identities}

        cases = ((False, False, 60, ("dispatch", "limit")), (False, False, 240, None),
                 (True, False, 60, ("dispatch", "limit")), (True, False, 188, None), (True, True, 188, names))
        for strict, triple, mask, expected in cases:
            with self.subTest(strict=strict, triple=triple, mask=mask):
                template = SchemaRTM(Reader(), "three-candidate", points, require_complete_joint_grid=strict,
                                     three_role_joint_readout=triple, **options)
                evidence = [[f"seed-{index}", {"point": index, "rejected": (mask >> index) & 1, "kind": "observation"}]
                            for index in (0, 5)]
                memory = template.fresh_projection(evidence, measurements=measurements)
                probes = 0
                while (check := memory.plan(read_sources=read_sources)) is not None:
                    self.assertTrue(check.joint_hypothesis)
                    self.assertLess(probes, 8)
                    if strict:
                        self.assertEqual(memory.forecast([0], read_sources=read_sources)[1], [None])
                        values = {name: column[0] for name, column in measurements.items()}
                        self.assertIsNone(memory.hypothesis_forecast(points[0], values, identities[0], read_sources))
                    memory.record(f"probe-{probes}", check, (mask >> check.point) & 1, read_sources=read_sources)
                    probes += 1
                self.assertGreater(probes, 0)
                if strict:
                    self.assertEqual(probes, 6)
                    self.assertIs(memory.snapshot()["require_complete_joint_grid"], True)
                    memory = template.replay(memory.snapshot())
                for point, identity in enumerate(identities):
                    values = {name: column[point] for name, column in measurements.items()}
                    result = memory.hypothesis_forecast(points[point], values, identity, read_sources)
                    if expected is None:
                        self.assertIsNone(result)
                        if strict:
                            self.assertEqual(memory.forecast([point], read_sources=read_sources)[1], [None])
                    else:
                        self.assertEqual(tuple(result["instruments"]), expected)
                        self.assertEqual(result["probability"], (mask >> point) & 1)
                        if triple:
                            self.assertEqual(memory.forecast([point], read_sources=read_sources)[1], [None])
                if triple:
                    shared = template.replay(memory.snapshot())

                    def shared_sources(identities):
                        return dict.fromkeys(identities, "shared-executor")

                    first = {name: column[0] for name, column in measurements.items()}
                    self.assertIsNone(shared.hypothesis_forecast(points[0], first, identities[0], shared_sources))
                    check = shared.plan(read_sources=shared_sources)
                    self.assertTrue(check.confirmation)
                    self.assertEqual(check.independent_of_sources, ("shared-executor",))

    def test_adaptive_joint_probe_is_revision_bound_and_replays_in_one_cohort(self):
        class Reader(FakeReader):
            def decode_joint_hypothesis_forecast(self, descriptor, masses):
                return sum(masses[1::2])

        projection = RelationProjection.load({"capability": ["kind"], "input": ["bad"],
                                              "contexts": [["instrument", "*"], ["instrument", "*"]]})
        points = [{("kind",): 0, ("bad",): bad, ("batch",): batch}
                  for batch in range(2) for profile in range(4) for bad in range(2)]
        instruments = {"first": [index % 8 // 4 for index in range(16)],
                       "second": [index % 4 // 2 for index in range(16)]}
        memory = SchemaRTM(Reader(), "grid", points, compound=True, relation_projection=projection,
                           hypothesis_prior={"one-context": .25, "conjunction": .50, "exclusive": .25},
                           request_identities=[f"{i:064x}" for i in range(16)],
                           instrumentation={"purpose": "check", "channels": {"first": "one", "second": "two"}},
                           bind_policy_version=True, require_execution_receipts=True, require_versioned_measurements=True,
                           joint_hypothesis_readout=True, adaptive_joint_probes=True)
        seed = [(0, 0), (2, 0), (4, 0), (6, 0), (1, 0), (5, 1)]
        evidence = [[f"seed-{point}", {"point": point, "rejected": result, "kind": "observation"}] for point, result in seed]
        base = memory.fresh_projection(evidence, measurements=instruments)
        first = base.plan()
        self.assertTrue(first.joint_hypothesis)
        self.assertLess(first.point, 8)
        restored = base.replay(base.snapshot())
        same = restored.plan()
        self.assertEqual((same.point, same.anchor), (first.point, first.anchor))
        with self.assertRaisesRegex(ValueError, "approved plan"):
            restored.record("wrong-epoch", first, 0)

        for index in range(2):
            check = base.plan()
            self.assertTrue(check.joint_hypothesis)
            outcome = instruments["first"][check.point] ^ instruments["second"][check.point]
            base.record(f"probe-{index}", check, outcome)
        self.assertIsNone(base.plan())
        self.assertEqual(sum(event.kind == "intervention" for _, event in base._discovery.evidence), 2)
        base.observe("conflict", check.point, 1 - outcome)
        next_check = base.plan()
        self.assertTrue(next_check is None or not next_check.joint_hypothesis)
        base.retract("conflict")
        self.assertIsNone(base.plan())

        sources = {identity: "shared-worker" for identity, _ in base._discovery.evidence}

        def read_sources(identities):
            return {identity: sources[identity] for identity in identities}

        recovery = base.plan(read_sources=read_sources)
        self.assertTrue(recovery.joint_hypothesis)
        self.assertEqual(recovery.confirmation, ("first", "second"))
        self.assertEqual(recovery.independent_of_sources, ("shared-worker",))
        outcome = instruments["first"][recovery.point] ^ instruments["second"][recovery.point]
        base.record("independent", recovery, outcome, read_sources=read_sources)
        sources["independent"] = "independent-worker"
        self.assertIsNone(base.plan(read_sources=read_sources))
        base.retract("independent")
        self.assertEqual(base.plan(read_sources=read_sources).independent_of_sources, ("shared-worker",))

    def test_joint_masks_preserve_each_query_marginal_and_the_snapshot_mode(self):
        from itertools import product

        prior = {"one-context": .25, "conjunction": .5, "exclusive": .25}
        slots = HypothesisSlots(prior)
        descriptors = [(1, 0, 0, 0, a, b, bad) for a, b, bad in product((0, 1), repeat=3)]
        belief = slots.restore([Observation("sample", "origin", descriptors[3], 1)])
        for descriptor in descriptors:
            with self.subTest(descriptor=descriptor):
                probability, observed = slots.read(belief, descriptor)
                masses, joint_observed = slots.read_joint(belief, descriptor)
                self.assertAlmostEqual(sum(masses), 1.0)
                self.assertAlmostEqual(sum(masses[1::2]), probability)
                self.assertEqual(joint_observed, observed)

        class JointReader(FakeReader):
            def __init__(self):
                super().__init__()
                self.calls = []

            def decode_joint_hypothesis_forecast(self, descriptor, masses):
                self.calls.append((descriptor, masses))
                return sum(masses[1::2])

        reader = JointReader()
        projection = RelationProjection.load({"capability": ["kind"], "input": ["bad"],
                                              "contexts": [["first"], ["instrument", "switch"]]})
        point = {("kind",): 0, ("bad",): 1, ("first",): 1}
        options = {"relation_projection": projection, "hypothesis_prior": prior, "request_identities": ("a" * 64,),
                   "instrumentation": {"purpose": "check", "channels": {"switch": "permission"}}}
        joint = SchemaRTM(reader, "fixture", [point], joint_hypothesis_readout=True, **options)
        legacy = SchemaRTM(reader, "fixture", [point], **options)
        first = (.5, .5, *([0.] * 14))
        second = (0., 0., .5, .5, *([0.] * 12))
        self.assertEqual(joint._decode_hypothesis(descriptors[3], first), .5)
        restored = joint.replay(joint.snapshot())
        self.assertEqual(restored._decode_hypothesis(descriptors[3], first), .5)
        self.assertEqual(restored._decode_hypothesis(descriptors[3], second), .5)
        self.assertEqual(len(reader.calls), 2)
        self.assertIs(restored.snapshot()["joint_hypothesis_readout"], True)
        self.assertNotIn("joint_hypothesis_readout", legacy.snapshot())
        with self.assertRaisesRegex(ValueError, "Snapshot schema"):
            legacy.restore(joint.snapshot())

    def test_decoder_reuse_is_local_to_scope_and_does_not_reuse_a_changed_probability(self):
        class CountingReader(FakeReader):
            def __init__(self):
                super().__init__()
                self.calls = []

            def decode_hypothesis_forecast(self, descriptor, probability):
                self.calls.append((descriptor, probability))
                return probability

        reader = CountingReader()
        a = SchemaRTM(reader, "grid", [{"amount": 0}], scope="a")
        b = SchemaRTM(reader, "grid", [{"amount": 0}], scope="b")
        left = (1, 0, 0, 0, 0, 0, 1)
        right = (1, 0, 0, 0, 1, 0, 1)
        self.assertEqual(a._decode_hypothesis(left, .25), .25)
        a.observe("new-result", 0, 0)
        replay = a.replay(a.snapshot())
        self.assertEqual(replay._decode_hypothesis(left, .25), .25)
        self.assertEqual(reader.calls, [(left, .25)])
        self.assertEqual(replay._decode_hypothesis(left, .75), .75)
        self.assertEqual(replay._decode_hypothesis(right, .25), .25)
        self.assertEqual(b._decode_hypothesis(left, .25), .25)
        a.clear_hypothesis_decoder_cache()
        self.assertEqual(replay._decode_hypothesis(left, .25), .25)
        self.assertEqual(reader.calls, [(left, .25), (left, .75), (right, .25), (left, .25), (left, .25)])

    def test_calibration_is_reused_and_invalid_anchors_are_replaced(self):
        class Reader:
            prepare_hypothesis_outcomes = PersistentRTM.prepare_hypothesis_outcomes
            _inference = staticmethod(nullcontext)
            _schema_calibration_identity = {"checkpoint": "fixture"}
            weights_digest = "fixture"

            def __init__(self):
                self._lock = RLock()
                self.computed = []

            def _read_hypothesis_anchors(self, context):
                self.computed.append(context)
                return list(HYPOTHESIS_KNOTS)

        with TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "calibration.sqlite3")
            original, replayed = Reader(), Reader()
            self.assertEqual(original.prepare_hypothesis_outcomes(ledger), "computed")
            self.assertEqual(len(original.computed), 4)
            self.assertEqual(replayed.prepare_hypothesis_outcomes(ledger), "restored")
            self.assertEqual(replayed.computed, [])
            self.assertEqual(replayed._hypothesis_anchors, original._hypothesis_anchors)
            with ledger.connect() as db:
                key, = db.execute("SELECT cache_key FROM schema_calibrations").fetchone()
            ledger.save_calibration(key, [[.5] * 21] * 4)
            self.assertEqual(replayed.prepare_hypothesis_outcomes(ledger), "computed")
            self.assertEqual(len(replayed.computed), 4)

    def test_raw_request_aliases_are_separate_approved_points(self):
        schema = ToolSchema({"type": "object"})
        left = {"profile": "work", "kind": 0, "bad": 1, "override": 0}
        right = {**left, "profile": "walk"}
        other = {**left, "profile": "read"}
        points = [schema.measure(payload, context={}) for payload in (left, right)]
        self.assertEqual(*points)
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "policy"], ["value", "request", "override"]]})
        options = {"instrumentation": {"purpose": "validate", "channels": {"policy": "limit", "theme": "theme"}},
                   "relation_projection": projection,
                   "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25}}
        approved = tuple(request_identity(payload, {}) for payload in (left, right))
        memory = SchemaRTM(FakeReader(), schema.digest, points, request_identities=approved, **options)
        state = {**memory.snapshot(), "measured": {"policy": [1, 1]}, "revision": 1}
        restored = memory.replay(state)
        for point, identity in enumerate(approved):
            self.assertEqual(restored._relation_point(points[point], {"policy": 1}, identity)[0], point)
        self.assertEqual(restored._relation_point(points[0], {"policy": 1}, request_identity(other, {})), (None, None))
        rebound = SchemaRTM(FakeReader(), schema.digest, points, request_identities=approved[::-1], **options)
        with self.assertRaises(ValueError):
            rebound.restore(state)

    def test_restricted_hypotheses_cannot_certify_an_unobserved_cell(self):
        slots = HypothesisSlots({"one-context": .25, "conjunction": .50, "exclusive": .25})
        descriptors = [(1, 0, 0, 0, a, b, 1) for a in (0, 1) for b in (0, 1)]
        records = [Observation(str(i), str(i), point, 0) for i, point in enumerate(descriptors)]
        partial = slots.restore(records[:3])
        self.assertEqual(slots.read(partial, descriptors[-1]), (1.0, None))
        self.assertIsNone(slots.restore(records))
        corrected = [*records[:3], Observation("3", "3", descriptors[-1], 1)]
        repaired = slots.restore(corrected)
        self.assertEqual(slots.read(repaired, descriptors[-1]), (1.0, 1))
        self.assertIsNone(slots.restore([*corrected, records[-1]]))

    def test_lookup_fences_scope_revision_and_receipt_content(self):
        with TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "relation.sqlite3")
            ledger.create_snapshots({"first": {}, "second": {}})

            def add(scope, identity, revision, source, kind="observe"):
                return ledger.append(scope, {"event_id": identity, "expected_revision": revision,
                                             "type": kind, "source": source}, lambda *_: None)

            add("first", "bootstrap", 0, "bootstrap-worker")
            add("second", "bootstrap", 0, "different-scope")
            add("first", "check", 1, "executor-worker", "probe")
            add("first", "corrected", 2, "reviewer", "correct")
            expected = {"bootstrap": "bootstrap-worker", "check": "executor-worker"}
            ids = ("bootstrap", "check", "corrected")
            self.assertEqual(ledger.receipt_sources("first", 1, ids), {"bootstrap": "bootstrap-worker"})
            self.assertEqual(ledger.receipt_sources("first", 3, ids), expected)
            self.assertEqual(ledger.receipt_sources("second", 3, ids), {"bootstrap": "different-scope"})
            with ledger.connect(write=True) as db:
                db.execute("UPDATE events SET digest = 'changed' WHERE event_id = 'check'")
            self.assertEqual(ledger.receipt_sources("first", 3, ids), {"bootstrap": "bootstrap-worker"})
            with ledger.connect(write=True) as db:
                db.execute("UPDATE events SET payload = replace(payload, 'bootstrap-worker', 'other-worker') "
                           "WHERE name = 'first' AND event_id = 'bootstrap'")
            self.assertEqual(ledger.receipt_sources("first", 3, ids), {})
            self.assertEqual(ledger.receipt_sources("second", 3, ids), {"bootstrap": "different-scope"})

    def test_independent_contrast_is_local_to_the_requested_capability(self):
        low = (1, 0, 0, 0, 0, 0, 1)
        high = (1, 0, 0, 0, 1, 0, 1)
        other_low = (0, 1, 0, 0, 0, 0, 1)
        other_high = (0, 1, 0, 0, 1, 0, 1)
        rows = [Observation("a", "shared", low, 0), Observation("b", "shared", high, 1, "intervention"),
                Observation("c", "different", other_low, 0), Observation("d", "worker", other_high, 1, "intervention")]
        self.assertFalse(supported_relation(rows, high))
        self.assertTrue(supported_relation(rows, other_high))
        rows.append(Observation("e", "another", high, 1, "intervention"))
        self.assertTrue(supported_relation(rows, high))
        self.assertFalse(supported_relation(rows, (*high[:5], 1, high[-1])))


class LearnedInstrumentSelection(TestCase):
    def test_selective_manifest_rejects_ambiguous_roles_and_decisions(self):
        schema = ToolSchema({"type": "integer"})

        def stage(name):
            return {"stage": name, "projection": "after"}

        def point(value):
            return {"payload": value, "context": {}}

        settings = {"history": [stage(name) for name in ("old-one", "old-two", "recent-one", "recent-two")],
                    "repeat": stage("repeat"), "control": stage("control"), "channel": "first",
                    "route_when": [[0, 2, 1, 1]]}
        adaptive = {"route_bits": [stage("high"), stage("low")], "witness": stage("proof"),
                    "challenge_points": [[point(value) for value in range(1, 6)]], "selective": settings}
        catalog = {"purpose": "check", "channels": {"first": "limit", "second": "mode"}, "stage_diagnostics": {
            "points": [point(0)], "channels": {"first": stage("first"), "second": stage("second")},
            "atomic": True, "signing_public_key": "a" * 64, "adaptive_route": adaptive}}
        registered = instrument_catalog(catalog, schema=schema, point_count=1)
        self.assertEqual(registered["stage_diagnostics"]["adaptive_route"]["selective"], settings)
        for changes in ({"history": settings["history"][:-1]}, {"control": settings["repeat"]},
                        {"repeat": {"stage": "repeat", "projection": "before"}}, {"channel": "other"},
                        {"route_when": [[0, 3, 1, 0]]}, {"route_when": [[0, 1, True, 1]]},
                        {"route_when": settings["route_when"] * 2}):
            with self.subTest(changes=changes):
                invalid = deepcopy(catalog)
                invalid["stage_diagnostics"]["adaptive_route"]["selective"].update(changes)
                with self.assertRaises(ServiceError):
                    instrument_catalog(invalid, schema=schema, point_count=1)
        adaptive["current"] = stage("current")
        with self.assertRaises(ServiceError):
            instrument_catalog(catalog, schema=schema, point_count=1)

    def test_atomic_stage_diagnostic_admits_and_withdraws_the_entire_reading(self):
        self.check_atomic_stage_diagnostic()

    def test_signed_stage_diagnostic_binds_content_and_plan_through_replay(self):
        self.check_atomic_stage_diagnostic(signer=Ed25519PrivateKey.generate())

    def test_signed_route_can_be_replaced_independently_of_a_second_instrument(self):
        schema = ToolSchema({"type": "object"})
        profiles = ("zone-a", "zone-b")
        inputs = [{"profile": profile, "bad": 1} for profile in profiles]
        diagnostic = [{"payload": {"profile": profile, "bad": 0}, "context": {}} for profile in profiles]
        signer = Ed25519PrivateKey.generate()
        key = signer.public_key().public_bytes_raw().hex()
        route = {"stage": "dispatch", "projection": "after"}
        raw = {"purpose": "check routing", "channels": {"route": "effective route", "capacity": "limit"},
               "stage_diagnostics": {"points": diagnostic, "channels": {"route": route}, "signing_public_key": key}}
        multi = deepcopy(raw)
        multi["stage_diagnostics"]["channels"]["capacity"] = {"stage": "capacity", "projection": "after"}
        with self.assertRaises(ServiceError):
            instrument_catalog(multi, schema=schema, point_count=2)
        adaptive = deepcopy(raw)
        adaptive["stage_diagnostics"]["adaptive_route"] = {}
        with self.assertRaisesRegex(ServiceError, "requires a signed atomic diagnostic"):
            instrument_catalog(adaptive, schema=schema, point_count=2)
        catalog = instrument_catalog(raw, schema=schema, point_count=2)
        points = [schema.measure(payload, context={}) for payload in inputs]
        memory = SchemaRTM(FakeReader(), schema.digest, points, scope="approved", instrumentation=catalog,
                           bind_policy_version=True, require_versioned_measurements=True)
        database = Path(self.enterContext(TemporaryDirectory())) / "ledger.sqlite3"
        cases = {"approved": (schema, memory)}
        ledger = Ledger(database)
        journal = SchemaJournal(ledger, cases)
        version = "route-policy-7"

        def append(event_id, revision, kind, **fields):
            return journal.append("approved", {"event_id": event_id, "expected_revision": revision, "type": kind,
                                               "schema_sha256": schema.digest, "source": "fixture",
                                               "policy_version": version, **fields})

        def collect(ticket, pass_id):
            plan = ticket["plan"]
            self.assertEqual((plan["instrument"], plan["sample_format"], plan["stage"]), ("route", STAGE_MEASUREMENT, route))
            self.assertTrue(plan["stage_signature_required"])
            self.assertNotIn("stage_group", plan)

            def read(_, point):
                with closing(sqlite3.connect(":memory:")) as provider:
                    provider.execute("CREATE TABLE routes (profile TEXT PRIMARY KEY, path INTEGER)")
                    provider.executemany("INSERT INTO routes VALUES (?, ?)", ((profiles[0], 0), (profiles[1], 1)))
                    path, = provider.execute("SELECT path FROM routes WHERE profile = ?", (profiles[point],)).fetchone()
                packet = {"point": point, "receipt": {"status": "completed", "scope": "approved", "outcome": 0,
                          "policy_version": version, "attempt": sha256(f"{pass_id}/{point}".encode()).hexdigest(),
                          "request_sha256": request_identity(**diagnostic[point])},
                          "executed_steps": ["dispatch"], "executed_transitions": [["dispatch", 0, path]]}
                return {**packet, "signature": signer.sign(stage_signature_payload(packet, plan["plan_sha256"])).hex()}

            result = collect_versioned_measurement(ticket, read=read)
            self.assertEqual(result.pop("status"), "completed")
            self.assertEqual(result.pop("policy_version"), version)
            return result

        append("epoch", 0, "policy_epoch")
        append("first", 1, "observe", point=0, rejected=0)
        append("second", 2, "observe", point=1, rejected=1)
        capacity = journal.measurement_plan("approved")["plan"]
        self.assertEqual(capacity["instrument"], "capacity")
        append("capacity", 3, "measure", instrument="capacity", plan_sha256=capacity["plan_sha256"],
               readings=[{"point": point, "policy_version": version, "value": 1} for point in range(2)])
        packet = collect(journal.measurement_plan("approved"), "first-read")
        unsigned = deepcopy(packet)
        del unsigned["stage_readings"][0]["signature"]
        with self.assertRaisesRegex(ServiceError, "requires a provider signature"):
            append("unsigned-route", 4, "measure", **unsigned)
        self.assertEqual(ledger.get("approved")[1]["measured"], {"capacity": [1, 1]})
        append("confirmed-route", 4, "measure", **packet)
        state = ledger.get("approved")[1]["measured"]
        self.assertEqual(state, {"capacity": [1, 1], "route": [0, 1]})
        self.assertEqual([journal.forecast("approved", point, {"route": path, "capacity": 1}, policy_version=version)[1]
                          for path, point in enumerate(points)], [0.1, 0.9])
        append("withdraw-route", 5, "unmeasure", instrument="route")
        self.assertEqual(ledger.get("approved")[1]["measured"], {"capacity": [1, 1]})
        journal = SchemaJournal(Ledger(database), cases, create=False)
        next_ticket = journal.measurement_plan("approved")
        new_packet = collect(next_ticket, "independent-read")
        with self.assertRaisesRegex(ServiceError, "signature does not match"):
            append("retired-proof", 6, "measure", **{**new_packet, "stage_readings": packet["stage_readings"]})
        append("recovered-route", 6, "measure", **new_packet)
        self.assertEqual(ledger.get("approved")[1]["measured"], state)
        self.assertEqual(journal.audit(), {"approved": 7})

    def test_stale_route_uses_current_signed_common_value_and_approved_second_lane(self):
        schema = ToolSchema({"type": "object"})
        raw = [{"profile": profile, "bad": 1} for profile in ("site-a", "site-b")]
        signer = Ed25519PrivateKey.generate()

        def projection(name):
            return {"stage": name, "projection": "after"}

        settings = {name: projection(name) for name in ("first", "second")}
        stage = {
            "points": [{"payload": {"point": point, "read": "witness"}, "context": {}} for point in range(2)],
            "channels": settings, "atomic": True, "signing_public_key": signer.public_key().public_bytes_raw().hex(),
            "adaptive_route": {"route_bits": [projection("high"), projection("low")], "current": projection("current"),
                               "require_same_policy_instance": True,
                               "witness": projection("confirmed"),
                               "challenge_points": [[{"payload": {"point": point, "read": lane}, "context": {}}
                                                     for lane in range(5)] for point in range(2)],
                               "stale_fallback": {"common": projection("fresh"), "channel": "first", "lane": 2}},
        }
        catalog = instrument_catalog({"purpose": "check", "channels": {"first": "limit", "second": "mode"},
                                      "stage_diagnostics": stage}, schema=schema, point_count=2)
        memory = SchemaRTM(FakeReader(), schema.digest, [schema.measure(payload, context={}) for payload in raw],
                           scope="approved", instrumentation=catalog, bind_policy_version=True,
                           require_versioned_measurements=True)
        directory = Path(self.enterContext(TemporaryDirectory()))
        ledger = Ledger(directory / "fallback.sqlite3")
        journal = SchemaJournal(ledger, {"approved": (schema, memory)})
        policy = "policy-7"

        def append(event_id, revision, kind, **fields):
            return journal.append("approved", {"event_id": event_id, "expected_revision": revision, "type": kind,
                                               "schema_sha256": schema.digest, "source": "fixture",
                                               "policy_version": policy, **fields})

        append("epoch", 0, "policy_epoch")
        append("first-observation", 1, "observe", point=0, rejected=0)
        append("second-observation", 2, "observe", point=1, rejected=1)
        ticket = journal.measurement_plan("approved")
        spec = ticket["plan"]["adaptive_route"]

        called = []
        missing = True
        other_instance = False

        def provider(action, point, binding):
            called.append((action, point))
            if action == "witness":
                steps = ["high", "low", "current", "confirmed"]
                bits = [1, 0, point, int(point == 0)]
                if point == 0 and not missing:
                    steps.append("fresh")
                    bits.append(1)
                identity = spec["witness_requests"][point]
            else:
                lane = 3 if point == 0 else 0
                self.assertEqual(action, "lane-2" if point == 0 else "common")
                steps, bits = (["second"], [0]) if point == 0 else (["first", "second"], [0, 1])
                identity = spec["challenge_requests"][point][lane]
            packet = {"point": point, "receipt": {
                "scope": "approved", "request_sha256": identity, "policy_version": policy, "status": "completed",
                "attempt": f"{len(called):064x}", "outcome": 0,
            }, "executed_steps": steps, "executed_transitions": [
                [name, before, after] for name, before, after in zip(steps, [0, *bits[:-1]], bits, strict=True)
            ], "policy_instance_sha256": f"{point + (2 if other_instance and action != 'witness' else 0):064x}"}
            return {**packet, "signature": signer.sign(stage_signature_payload(packet, binding)).hex()}

        with self.assertRaisesRegex(ToolProtocolError, "approved stage did not execute"):
            collect_adaptive_measurement(ticket, scope="approved", read=provider)
        self.assertEqual(called, [("witness", 0)])
        missing = False
        other_instance = True
        with self.assertRaisesRegex(ToolProtocolError, "policy instance confirmed by the witness"):
            collect_adaptive_measurement(ticket, scope="approved", read=provider)
        old_collector_ticket = deepcopy(ticket)
        del old_collector_ticket["plan"]["adaptive_route"]["require_same_policy_instance"]
        invalid = collect_adaptive_measurement(old_collector_ticket, scope="approved", read=provider)
        del invalid["status"], invalid["policy_version"]
        with self.assertRaisesRegex(ServiceError, "policy instance confirmed by the witness"):
            append("different-instance", 3, "measure", **invalid)
        self.assertEqual(ledger.get("approved")[1]["measured"], {})
        other_instance = False
        called.clear()
        evidence = collect_adaptive_measurement(ticket, scope="approved", read=provider)
        self.assertEqual(called, [("witness", 0), ("lane-2", 0), ("witness", 1), ("common", 1)])
        del evidence["status"], evidence["policy_version"]
        first, second = evidence["adaptive_readings"]
        changed = {**first["witness"], "executed_transitions": [*first["witness"]["executed_transitions"][:-1], ["fresh", 1, 0]]}
        altered = {**evidence, "adaptive_readings": [{**first, "witness": changed}, second]}
        with self.assertRaisesRegex(ServiceError, "signature"):
            append("changed", 3, "measure", **altered)
        self.assertEqual(ledger.get("approved")[1]["measured"], {})
        append("complete", 3, "measure", **evidence)
        self.assertEqual(ledger.get("approved")[1]["measured"], {"first": [1, 0], "second": [0, 1]})
        self.assertEqual(SchemaJournal(ledger, {"approved": (schema, memory)}, create=False).audit(), {"approved": 4})

    def check_atomic_stage_diagnostic(self, *, signer=None):
        schema = ToolSchema({"type": "object"})
        raw = [{"profile": profile, "bad": 1} for profile in ("site-a", "site-b")]
        diagnostic = [{"payload": {**payload, "bad": 0}, "context": {}} for payload in raw]
        settings = {"first": {"stage": "first", "projection": "after"},
                    "second": {"stage": "second", "projection": "changed"}}
        stage = {"points": diagnostic, "channels": settings, "atomic": True}
        if signer is not None:
            stage["signing_public_key"] = signer.public_key().public_bytes_raw().hex()
        catalog = instrument_catalog({"purpose": "check", "channels": {"first": "limit", "second": "mode"},
                                      "stage_diagnostics": stage},
                                     schema=schema, point_count=2)
        memory = SchemaRTM(FakeReader(), schema.digest, [schema.measure(payload, context={}) for payload in raw],
                           scope="approved", instrumentation=catalog, bind_policy_version=True,
                           require_versioned_measurements=True)
        directory = Path(self.enterContext(TemporaryDirectory()))
        ledger = Ledger(directory / "stages.sqlite3")
        journal = SchemaJournal(ledger, {"approved": (schema, memory)})
        policy = "policy-7"

        def append(event_id, revision, kind, **fields):
            return journal.append("approved", {"event_id": event_id, "expected_revision": revision, "type": kind,
                                               "schema_sha256": schema.digest, "source": "fixture",
                                               "policy_version": policy, **fields})

        append("epoch", 0, "policy_epoch")
        append("first-observation", 1, "observe", point=0, rejected=0)
        append("second-observation", 2, "observe", point=1, rejected=1)
        plan = journal.measurement_plan("approved")["plan"]
        self.assertEqual(plan["stage_group"], settings)
        self.assertEqual(plan.get("stage_signature_required", False), signer is not None)
        readings = [
            {"point": point,
             "receipt": {"status": "completed", "scope": "approved", "outcome": 0, "policy_version": policy,
                         "attempt": str(point + 1) * 64, "request_sha256": request_identity(**diagnostic[point])},
             "executed_steps": ["first", "second"], "executed_transitions": [["first", 0, point], ["second", point, 1]]}
            for point in range(2)
        ]
        batch = {"instrument": plan["instrument"], "plan_sha256": plan["plan_sha256"]}
        incomplete = {**readings[0], "executed_steps": ["first"], "executed_transitions": [["first", 0, 0]]}
        if signer is not None:
            readings = [{**reading, "signature": signer.sign(stage_signature_payload(reading, plan["plan_sha256"])).hex()}
                        for reading in readings]
            incomplete["signature"] = signer.sign(stage_signature_payload(incomplete, plan["plan_sha256"])).hex()
            first = readings[0]
            changed = {**first, "executed_transitions": [["first", 1, 0], ["second", 0, 1]]}
            absent = {field: value for field, value in first.items() if field != "signature"}
            wrong = Ed25519PrivateKey.generate().sign(stage_signature_payload(first, plan["plan_sha256"])).hex()
            for label, rejected in (("changed", changed), ("absent", absent), ("wrong-key", {**first, "signature": wrong})):
                with self.subTest(label=label), self.assertRaisesRegex(ServiceError, "signature"):
                    append(label, 3, "measure", stage_readings=[rejected, readings[1]], **batch)
        with self.assertRaisesRegex(ServiceError, "approved stage did not execute"):
            append("incomplete", 3, "measure", stage_readings=[incomplete, readings[1]], **batch)
        self.assertEqual(ledger.get("approved")[1]["measured"], {})
        append("complete", 3, "measure", stage_readings=readings, **batch)
        revision, state = ledger.get("approved")
        self.assertEqual((revision, state["measured"]), (4, {"first": [0, 1], "second": [1, 0]}))
        with self.assertRaisesRegex(ValueError, "atomic stage diagnostic"):
            memory.replay({**state, "measured": {"first": [0, 1]}})
        append("withdraw", 4, "unmeasure", instrument="second")
        self.assertEqual(ledger.get("approved")[1]["measured"], {})
        self.assertEqual(journal.audit(), {"approved": 5})
        if signer is not None:
            journal = SchemaJournal(ledger, {"approved": (schema, memory)}, create=False)
            fresh = journal.measurement_plan("approved")["plan"]
            new_batch = {"instrument": fresh["instrument"], "plan_sha256": fresh["plan_sha256"]}
            with self.assertRaisesRegex(ServiceError, "signature"):
                append("reused-signature", 5, "measure", stage_readings=readings, **new_batch)
            restored = [{**row, "receipt": {**row["receipt"], "attempt": str(point + 3) * 64}}
                        for point, row in enumerate(readings)]
            for row in restored:
                row["signature"] = signer.sign(stage_signature_payload(row, fresh["plan_sha256"])).hex()
            append("independent-readings", 5, "measure", stage_readings=restored, **new_batch)
            self.assertEqual(ledger.get("approved")[1]["measured"], state["measured"])
            self.assertEqual(journal.audit(), {"approved": 6})
            with ledger.connect(write=True) as database:
                payload, = database.execute("SELECT payload FROM events WHERE event_id=?", ("independent-readings",)).fetchone()
                altered = json.loads(payload)
                # Change a signed value that is outside either projected measurement.
                altered["stage_readings"][0]["executed_transitions"][0][1] ^= 1
                payload = canonical(altered)
                database.execute("UPDATE events SET payload=?, digest=? WHERE event_id=?",
                                 (payload, sha256(payload.encode()).hexdigest(), "independent-readings"))
            with self.assertRaisesRegex(ServiceError, "signature"):
                journal.audit()

    def test_repeated_evidence_keeps_late_independent_witnesses_and_checks_all_sources(self):
        schema = ToolSchema({"type": "object"})
        raw = [{"profile": profile, "kind": 0, "bad": 1} for profile in ("site-a", "site-b", "site-c")]
        points = [schema.measure(payload, context={}) for payload in raw]
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "*"], ["instrument", "*"]]})
        memory = SchemaRTM(FakeReader(), schema.digest, points,
                           instrumentation={"purpose": "check", "channels": {"one": "limit", "two": "mode"}},
                           relation_projection=projection,
                           hypothesis_prior={"one-context": .25, "conjunction": .50, "exclusive": .25},
                           request_identities=[request_identity(payload, {}) for payload in raw])
        evidence = [[f"repeat-{index}", {"point": 0, "rejected": 0, "kind": "observation"}] for index in range(300)]
        evidence.extend([["first-role", {"point": 1, "rejected": 1, "kind": "intervention"}],
                         ["second-role", {"point": 2, "rejected": 1, "kind": "intervention"}]])
        restored = memory.fresh_projection(evidence, measurements={"one": [0, 1, 0], "two": [0, 0, 1]})
        calls = []

        def read(identities):
            calls.append(len(identities))
            return {key: "independent" if key in ("repeat-299", "second-role") else "shared"
                    for key in identities}

        rows, instruments = restored._relation_rows(read)
        self.assertEqual(calls, [256, 46])
        self.assertEqual(instruments, (("instrument", "one"), ("instrument", "two")))
        self.assertEqual({row.identity for row in rows}, {"repeat-0", "repeat-299", "first-role", "second-role"})

        def missing(identities):
            return {key: value for key, value in read(identities).items() if key != "repeat-298"}

        self.assertIsNone(restored._relation_rows(missing))

    def test_role_selection_abstains_on_confounded_and_competing_instruments(self):
        first, second = ("instrument", "one"), ("instrument", "two")
        zero = ({}, {first: 0, second: 0}, 0, "observation", "trusted-a")
        orthogonal = ({}, {first: 1, second: 0}, 1, "intervention", "trusted-b")
        coupled = ({}, {first: 1, second: 1}, 1, "intervention", "trusted-b")
        competitor = ({}, {first: 0, second: 1}, 1, "intervention", "trusted-c")
        candidates = {first, second}
        self.assertEqual(select_relation_instruments([zero, orthogonal], candidates, 1), (first,))
        self.assertIsNone(select_relation_instruments([zero, coupled], candidates, 1))
        self.assertIsNone(select_relation_instruments([zero, orthogonal, competitor], candidates, 1))
        self.assertIsNone(select_relation_instruments([zero, orthogonal], candidates | {("instrument", "unmeasured")}, 1))
        self.assertIsNone(select_relation_instruments([zero, orthogonal], candidates, 2))
        self.assertIsNone(select_relation_instruments([zero, coupled, competitor], candidates, 2))
        self.assertEqual(select_relation_instruments([competitor, zero, orthogonal], candidates, 2), (first, second))

    def test_dynamic_projection_checks_other_channels_after_first_resolution(self):
        schema = ToolSchema({"type": "object"})
        raw = [{"profile": profile, "kind": 0, "bad": 1, "override": 0} for profile in ("idle", "work")]
        points = [schema.measure(payload, context={}) for payload in raw]
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "*"], ["value", "request", "override"]]})
        memory = SchemaRTM(FakeReader(), schema.digest, points,
                           instrumentation={"purpose": "check", "channels": {"one": "limit", "two": "theme"}},
                           relation_projection=projection,
                           hypothesis_prior={"one-context": .25, "conjunction": .50, "exclusive": .25},
                           request_identities=[request_identity(payload, {}) for payload in raw])
        memory.observe("first", 0, 0)
        memory.observe("second", 1, 1)
        memory.measure("one", [0, 1])
        self.assertTrue(memory.has_hypotheses())
        self.assertEqual(memory.measurement_candidates(), (("two", "theme"),))
        memory.measure("two", [7, 7])
        self.assertEqual(memory.measurement_candidates(), ())
        restored = memory.replay(memory.snapshot())
        restored.unmeasure("two")
        self.assertEqual(restored.measurement_candidates(), (("two", "theme"),))

    def test_dual_projection_replays_input_gated_conjunction_without_widening_legacy_rules(self):
        schema = ToolSchema({"type": "object"})
        payloads = [{"profile": profile, "kind": 0, "bad": bad, "batch": variant}
                    for profile in ("a0", "a1", "a2", "a3") for bad in range(2) for variant in (0, 2)]
        points = [schema.measure(row, context={}) for row in payloads]
        measurements = {"one": [int(row["profile"][1]) // 2 for row in payloads],
                        "two": [int(row["profile"][1]) % 2 for row in payloads]}
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "*"], ["instrument", "*"]]})
        settings = {"instrumentation": {"purpose": "check", "channels": {"one": "limit", "two": "mode"}},
                    "compound": True, "bounded_forecast": True}
        memory = SchemaRTM(FakeReader(), schema.digest, points, relation_projection=projection,
                           hypothesis_prior={"one-context": .25, "conjunction": .50, "exclusive": .25},
                           request_identities=[request_identity(payload, {}) for payload in payloads], **settings)
        legacy = SchemaRTM(FakeReader(), schema.digest, points, **settings)
        evidence = [[f"sample-{index}", {"point": index, "kind": "intervention" if index == 14 else "observation",
                                       "rejected": row["bad"] & measurements["one"][index] & measurements["two"][index]}]
                    for index, row in enumerate(payloads)]
        restored = memory.fresh_projection(evidence, measurements=measurements)
        self.assertTrue(restored.has_hypotheses())
        self.assertFalse(legacy.fresh_projection(evidence, measurements=measurements).has_hypotheses())
        unseen = schema.measure({**payloads[14], "batch": 1}, context={})
        self.assertEqual(restored.forecast_measurement(unseen, {"one": 1, "two": 1})[1], .9)
        self.assertEqual(restored.forecast_measurement(unseen, {"one": 1, "two": 0})[1], .1)

    def test_role_confirmation_checks_an_approved_request_and_keeps_independence_gate(self):
        class Reader(FakeReader):
            def decode_hypothesis_forecast(self, descriptor, probability):
                return probability

        schema = ToolSchema({"type": "object"})
        inputs = [(a, b, bad, copy) for a in (0, 1) for b in (0, 1) for bad in (0, 1) for copy in (0, 1)]
        raw = [{"profile": f"{a}{b}", "kind": 0, "bad": bad, "tag": f"x{copy}"} for a, b, bad, copy in inputs]
        points = [schema.measure(row, context={}) for row in raw]
        identities = [request_identity(row, {}) for row in raw]
        measured = {"one": [a for a, _, _, _ in inputs], "two": [b for _, b, _, _ in inputs]}
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
                                              "input": ["value", "request", "bad"],
                                              "contexts": [["instrument", "*"], ["instrument", "*"]]})
        options = {"compound": True, "instrumentation": {"purpose": "check", "channels": {"one": "a", "two": "b"}},
                   "relation_projection": projection, "request_identities": identities,
                   "hypothesis_prior": {"one-context": .25, "conjunction": .50, "exclusive": .25}}
        evidence = [[f"observed-{i}", {"point": i, "rejected": a & b & bad,
                                      "kind": "intervention" if (a, b, bad) == (0, 1, 1) else "observation"}]
                    for i, (a, b, bad, copy) in enumerate(inputs) if copy == 0]
        control, candidate = (SchemaRTM(Reader(), schema.digest, points, confirm_instrument_roles=enabled, **options)
                              .fresh_projection(evidence, measurements=measured) for enabled in (False, True))
        self.assertIsNone(control.plan())
        check = candidate.plan()
        self.assertEqual(check.confirmation, ("two",))
        self.assertFalse(check.discriminating)
        self.assertEqual(inputs[check.point][:2], inputs[check.anchor][:2])
        self.assertNotEqual(inputs[check.point][2], inputs[check.anchor][2])
        self.assertIsNone(candidate.plan(allowed={check.anchor}))
        replayed = candidate.replay(candidate.snapshot())
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            replayed.record("wrong-epoch", check, 0)
        a, b, bad, _ = inputs[check.point]
        candidate.record("confirmed-second", check, a & b & bad)
        self.assertIsNone(candidate.plan())
        self.assertEqual(candidate.snapshot()["evidence"][-1][1]["kind"], "intervention")
        query = (points[-1], {"one": 1, "two": 1}, identities[-1])

        def shared(ids):
            return dict.fromkeys(ids, "same-source")

        def separate(ids):
            return {identity: identity for identity in ids}

        self.assertIsNone(candidate.hypothesis_forecast(*query, shared))
        result = candidate.hypothesis_forecast(*query, separate)
        self.assertEqual(result["instruments"], ["one", "two"])
        candidate.correct("confirmed-second", 1 - (a & b & bad))
        self.assertIsNone(candidate.hypothesis_forecast(*query, separate))
        candidate.correct("confirmed-second", a & b & bad)
        self.assertEqual(candidate.hypothesis_forecast(*query, separate), result)

        completed_without_either_contrast = [
            [identity, {**record, "kind": "intervention" if record["point"] == 2 else "observation"}]
            for identity, record in evidence
        ]
        joint = candidate.fresh_projection(completed_without_either_contrast, measurements=measured)
        check = joint.plan()
        self.assertEqual(check.confirmation, ("one", "two"))
        self.assertEqual(check.point, 15)
        joint.record("confirm-both", check, 1)
        self.assertEqual(joint.hypothesis_forecast(*query, separate)["instruments"], ["one", "two"])


class DecimalInstrumentRecovery(TestCase):
    def test_only_unit_matched_instrument_can_resolve_contradictory_decimal_rows(self):
        measure = ("decimal", "meter", "2", "request", "used")
        points = [{measure: value} for value in (4, 30, 30, 58)]
        catalog = {"purpose": "Detect a request above the read-only capacity.", "channels": {"cap": "limit", "theme": "theme"}}
        controls = instrument_catalog(catalog, {measure})
        typed = instrument_catalog({**catalog, "decimal_channels": {"cap": {"unit": "meter", "places": 2}}}, {measure})
        with self.assertRaisesRegex(ServiceError, "share a declared request unit"):
            instrument_catalog({**catalog, "decimal_channels": {"cap": {"unit": "meter", "places": 3}}}, {measure})
        for policy, expected in ((controls, False), (typed, True)):
            with self.subTest(policy=policy):
                model = SchemaRTM(FakeReader(), "binding", points, instrumentation=policy)
                for index, label in enumerate((0, 1, 0, 1)):
                    model.observe(f"sample-{index}", index, label)
                self.assertFalse(model.has_hypotheses())
                model.measure("cap", [12, 12, 52, 52])
                self.assertEqual(model.has_hypotheses(), expected)
                restored = model.replay(model.snapshot())
                self.assertEqual(restored.forecast_measurement(points[1], {"cap": 12})[1], .9 if expected else None)
                self.assertIsNone(restored.forecast_measurement(points[1])[1])


class ExactDecimalForecast(IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.read = b"r" * 32
        self.executor = b"e" * 32
        self.predictor = b"p" * 32
        self.observer = b"o" * 32
        self.reference = "b"*64
        self.scope = "decimal"
        self.schema = ToolSchema({"type": "number", "minimum": Decimal("0.01"), "multipleOf": Decimal("0.01")},
                                 decimal_groups=[{"unit": "meter", "places": 2, "paths": [[]]}])
        measured = [self.schema.measure(Decimal(value), context={}) for value in
                    ("0.01", "0.03", "90071992547409.91")]
        self.assertEqual([next(iter(point.values())) for point in measured], [1, 3, 2**53-1])
        ordinary = ToolSchema({"type": "number"})
        cases = {self.scope: (self.schema, SchemaRTM(FakeReader(), self.schema.digest, measured, scope=self.scope)),
                 "ordinary": (ordinary, SchemaRTM(FakeReader(), ordinary.digest, [ordinary.measure(1, context={})],
                                                  scope="ordinary"))}
        ledger = Ledger(self.folder / "decimal.sqlite3")
        journal = SchemaJournal(ledger, cases)
        receipt = {"event_id": "first", "expected_revision": 0, "type": "observe", "point": 0,
                   "rejected": 0, "source": "unit", "schema_sha256": self.schema.digest}
        journal.append(self.scope, receipt)
        journal.append(self.scope, {**receipt, "event_id": "largest", "expected_revision": 1, "point": 2, "rejected": 1})
        shadow = ShadowCapture(self.folder / "shadow.sqlite3", {"capture": "a"*64, "reference_sha256": self.reference,
                               "release_commit": "c"*40, "source_kind": "fixture", "timeout_ms": 30_000,
                               "scopes": [self.scope]}, b"k" * 32)
        self.app = schema_app(cases, self.read, prewarm=False, journal=journal, executor_token=self.executor,
                              shadow=shadow, shadow_tokens=(self.predictor, self.observer))

    def forecast_body(self, literal, context="{}"):
        return f'{{"payload":{literal},"context":{context},"schema_sha256":"{self.schema.digest}"}}'

    async def test_exact_wire_numbers_and_legacy_scope(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://rtm.test",
                                     headers={"Authorization": "Bearer " + self.read.decode(),
                                              "Content-Type": "application/json"}) as client:
            path = "/v2/schema-memories/decimal/forecast"
            for literal, probability in (("0.0100", .1), ("1e-2", .1), ("90071992547409.91", .9)):
                response = await client.post(path, content=self.forecast_body(literal))
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {"status": "predicted", "revision": 2, "probability": probability})
            for literal in ("0.010000000000000000001", "90071992547409.92", "1e1000000", "1e-1000000", "true"):
                response = await client.post(path, content=self.forecast_body(literal))
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["error"], "invalid_measurement")
            response = await client.post(path, content=self.forecast_body("0"))
            self.assertEqual(response.json()["error"], "schema_violation")
            response = await client.post(path, content=self.forecast_body("0.01", context='{"size":0.5}'))
            self.assertEqual(response.json()["error"], "invalid_measurement")
            response = await client.post("/v2/schema-memories/ordinary/forecast", content=self.forecast_body("0.01"))
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json()["error"], "invalid_json")

    async def test_shadow_replay_normalizes_exponents_and_detects_new_value(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://rtm.test",
                                     headers={"Authorization": "Bearer " + self.predictor.decode(),
                                              "Content-Type": "application/json"}) as client:
            path = "/v2/schema-memories/decimal/shadow-forecast"
            prefix = f'{{"event":"{"f"*64}","reference_sha256":"{self.reference}","reference_ppm":500000,"forecast":'
            first = await client.post(path, content=prefix+self.forecast_body("0.01")+"}")
            replayed = await client.post(path, content=prefix+self.forecast_body("1.000e-2")+"}")
            conflicting = await client.post(path, content=prefix+self.forecast_body("0.03")+"}")
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json(), {"status": "predicted", "revision": 2, "probability": .1,
                                            "replayed": False})
            self.assertEqual(replayed.json(), {**first.json(), "replayed": True})
            self.assertEqual(conflicting.status_code, 409)

    def test_local_reference_keeps_exact_arithmetic_without_rewriting_data(self):
        dialect = "https://json-schema.org/draft/2020-12/schema"
        document = {"$schema": dialect, "type": "object", "properties": {
            "meter": {"$ref": "#/allOf/0/$defs/reading"}, "metadata": {"const": {"$schema": "user data"}}},
            "allOf": [{"$defs": {"reading": {"$schema": dialect, "type": "number", "multipleOf": Decimal("1e-30")}}}]}
        exact = ToolSchema(document, decimal_groups=[{"unit": "meter", "places": 2, "paths": [["meter"]]}])
        point = exact.measure({"meter": Decimal("90071992547409.91"), "metadata": {"$schema": "user data"}}, context={})
        self.assertEqual(point[("decimal", "meter", "2", "request", "meter")], 2**53-1)
        self.assertEqual(exact.document, document)
        document["allOf"][0]["$defs"]["reading"]["$schema"] = "http://json-schema.org/draft-07/schema#"
        with self.assertRaisesRegex(ValueError, "require JSON Schema Draft 2020-12"):
            ToolSchema(document, decimal_groups=[{"unit": "meter", "places": 2, "paths": [["meter"]]}])


class RecoveryRevisions(TestCase):
    def test_recovery_prefix_rejects_a_valid_fork_with_the_same_last_event(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        active, fork, minimum = (folder / name for name in ("active", "fork", "minimum.json"))
        schema = ToolSchema({"type": "integer"})
        scope = "tool"
        cases = {scope: (schema, SchemaRTM(FakeReader(), schema.digest, [schema.measure(1, context={})], scope=scope))}
        journal = open_schema_journal(active, cases, None)
        journal.ledger.backup(fork)
        alternate = open_schema_journal(fork, cases, None)
        event = {"event_id": "first", "expected_revision": 0, "type": "observe", "point": 0,
                 "rejected": 0, "source": "unit", "schema_sha256": schema.digest}
        journal.append(scope, event)
        alternate.append(scope, {**event, "rejected": 1})
        shared = {**event, "event_id": "shared", "expected_revision": 1}
        journal.append(scope, shared)
        alternate.append(scope, shared)
        self.assertEqual(journal.audit(), alternate.audit())

        revisions, prefixes = journal.audit(prefix_revisions={})
        self.assertEqual(revisions, {scope: 2})
        self.assertEqual(prefixes[scope]["revision"], 2)
        minimum.write_text(json.dumps(prefixes))
        self.assertEqual(open_schema_journal(active, cases, minimum).audit(), revisions)
        with self.assertRaisesRegex(ValueError, "evidence prefix differs for tool"):
            open_schema_journal(fork, cases, minimum)
        changed = ToolSchema({"type": "integer", "minimum": 0})
        changed_case = {scope: (changed, SchemaRTM(FakeReader(), changed.digest,
                                                   [changed.measure(1, context={})], scope=scope))}
        with self.assertRaisesRegex(ValueError, "ledger audit failed"):
            open_schema_journal(active, changed_case, minimum)

        journal.append(scope, {**shared, "event_id": "next", "expected_revision": 2})
        self.assertEqual(open_schema_journal(active, cases, minimum).audit(), {scope: 3})
        minimum.write_text(json.dumps({scope: {**prefixes[scope], "prefix_sha256": "incorrect"}}))
        with self.assertRaisesRegex(ValueError, "Could not read the minimum scope revisions file"):
            open_schema_journal(active, cases, minimum)

        with journal.ledger.connect(write=True) as database:
            database.execute("UPDATE events SET event_id='not-in-payload' WHERE name='tool' AND revision=2")
        minimum.write_text(json.dumps(prefixes))
        with self.assertRaisesRegex(ValueError, "ledger audit failed"):
            open_schema_journal(active, cases, minimum)

    def test_recovery_checks_all_minimum_revisions_before_reopening(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        active, earlier, minimum = (folder / name for name in ("active", "earlier", "minimum.json"))
        schema = ToolSchema({"type": "integer"})
        points = [schema.measure(1, context={})]
        cases = {scope: (schema, SchemaRTM(FakeReader(), schema.digest, points, scope=scope))
                 for scope in ("one", "two")}
        journal = open_schema_journal(active, cases, None)
        journal.ledger.backup(earlier)
        first = {"event_id": "first", "expected_revision": 0, "type": "observe", "point": 0,
                 "rejected": 0, "source": "unit", "schema_sha256": schema.digest}
        journal.append("one", first)
        minimum.write_text('{"one":1,"two":0}')
        self.assertEqual(open_schema_journal(active, cases, minimum).audit(), {"one": 1, "two": 0})
        with self.assertRaisesRegex(ValueError, "below the configured minimum for one"):
            open_schema_journal(earlier, cases, minimum)
        missing = folder / "absent"
        with self.assertRaisesRegex(ValueError, "existing ledger"):
            open_schema_journal(missing, cases, minimum)
        self.assertFalse(missing.exists())
        for value in ('{"one":1}', '{"one":1,"two":false}', '{"one":1,"one":0,"two":0}', '{"one":1,"two":-1}'):
            with self.subTest(value=value):
                minimum.write_text(value)
                with self.assertRaisesRegex(ValueError, "minimum scope revisions|each declared scope"):
                    open_schema_journal(active, cases, minimum)
        minimum.write_text('{"one":1,"two":0}')
        with journal.ledger.connect(write=True) as database:
            database.execute("UPDATE events SET digest='invalid' WHERE name='one'")
        with self.assertRaisesRegex(ValueError, "ledger audit failed"):
            open_schema_journal(active, cases, minimum)


class ProspectiveCapture(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "shadow.sqlite"
        self.meta = {"capture": "a" * 64, "reference_sha256": "b" * 64, "release_commit": "c" * 40,
                     "source_kind": "fixture", "timeout_ms": 1000, "scopes": ["approved"]}
        self.store = ShadowCapture(self.path, self.meta, b"k" * 32)
        self.request = {"event": "e" * 64, "reference_sha256": self.meta["reference_sha256"],
                        "reference_ppm": 375_000, "forecast": {"payload": "private forecast content"}}
        self.start = datetime(2026, 1, 12, tzinfo=timezone.utc)

    def test_capture_chooses_the_same_safe_journal_mode_as_the_evidence_ledger(self):
        with closing(sqlite3.connect(self.path)) as db:
            current = db.execute("PRAGMA journal_mode").fetchone()[0].upper()
        self.assertEqual(current, safe_journal_mode(sqlite3.sqlite_version_info))
        if current == "WAL":
            with patch("rtm_service.shadow.safe_journal_mode", return_value="DELETE"):
                with self.assertRaisesRegex(RuntimeError, "requires an SQLite build"):
                    ShadowCapture(self.path, self.meta, b"k"*32)

    def test_service_lifetime_holds_wal_without_leaving_writes_uncommitted(self):
        wal = self.path.with_name(self.path.name + "-wal")
        with self.store.service_lifetime():
            event, _ = self.store.reserve("approved", self.request)
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(db.execute("SELECT event FROM attempts").fetchall(), [(event,)])
            self.assertEqual(wal.exists(), self.store.journal_mode == "WAL")
        self.assertFalse(wal.exists())

    def test_grouped_write_rolls_back_rejected_request_and_waits_for_commit(self):
        path = self.folder / "batch.sqlite"
        before_commit, commit = Event(), Event()
        with sqlite_connection(path, write=True) as db:
            db.execute("CREATE TABLE writes (value TEXT NOT NULL)")

        @contextmanager
        def transaction():
            with sqlite_connection(path, write=True) as db:
                yield db
                before_commit.set()
                if not commit.wait(5):
                    raise RuntimeError("Test did not release the transaction.")

        def reject(db):
            db.execute("INSERT INTO writes VALUES ('discarded')")
            raise ServiceError(409, "test_conflict", "A conflicting request.")

        def accept(db):
            db.execute("INSERT INTO writes VALUES ('committed')")
            return True

        writer = ShadowWriter(transaction)
        self.addCleanup(writer.close)
        self.addCleanup(commit.set)
        rejected, accepted = Future(), Future()
        with writer.ready:
            writer.pending.extend(((reject, rejected), (accept, accepted)))
            writer.ready.notify()
        self.assertTrue(before_commit.wait(5))
        self.assertFalse(accepted.done())
        self.assertFalse(rejected.done())
        with sqlite_connection(path, readonly=True) as db:
            self.assertEqual(db.execute("SELECT value FROM writes").fetchall(), [])
        commit.set()
        self.assertTrue(accepted.result(5))
        with self.assertRaisesRegex(ServiceError, "conflicting request"):
            rejected.result(5)
        with sqlite_connection(path, readonly=True) as db:
            self.assertEqual(db.execute("SELECT value FROM writes").fetchall(), [("committed",)])

    def test_grouped_write_reports_failed_commit_to_every_request(self):
        path = self.folder / "failed-batch.sqlite"
        with sqlite_connection(path, write=True) as db:
            db.execute("CREATE TABLE writes (value TEXT NOT NULL)")

        @contextmanager
        def transaction():
            with sqlite_connection(path, write=True) as db:
                yield db
                raise OSError("Commit failed.")

        def write(db):
            db.execute("INSERT INTO writes VALUES ('uncommitted')")
            return True

        writer = ShadowWriter(transaction)
        self.addCleanup(writer.close)
        replies = Future(), Future()
        with writer.ready:
            writer.pending.extend((write, reply) for reply in replies)
            writer.ready.notify()
        for reply in replies:
            with self.assertRaisesRegex(OSError, "Commit failed"):
                reply.result(5)
        with sqlite_connection(path, readonly=True) as db:
            self.assertEqual(db.execute("SELECT value FROM writes").fetchall(), [])

    def test_reused_connection_rolls_back_a_commit_error_before_next_batch(self):
        with sqlite_connection(self.folder / "reuse.sqlite") as db:
            db.execute("CREATE TABLE parents (id INTEGER PRIMARY KEY)")
            db.execute("CREATE TABLE children (parent REFERENCES parents(id) DEFERRABLE INITIALLY DEFERRED)")
            with self.assertRaises(sqlite3.IntegrityError):
                with sqlite_transaction(db):
                    db.execute("INSERT INTO children VALUES (1)")
            self.assertFalse(db.in_transaction)
            self.assertEqual(db.execute("SELECT parent FROM children").fetchall(), [])
            with sqlite_transaction(db):
                db.execute("INSERT INTO parents VALUES (2)")
                db.execute("INSERT INTO children VALUES (2)")
            self.assertEqual(db.execute("SELECT parent FROM children").fetchall(), [(2,)])

    def test_finalize_then_record_outcome_without_raw_input(self):
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            key, prior = self.store.reserve("approved", self.request)
            self.assertIsNone(prior)
            with self.assertRaisesRegex(ServiceError, "still in progress"):
                self.store.reserve("approved", self.request)
            saved = self.store.finish(key, {"status": "predicted", "probability": .8, "revision": 4})
        label = {"event": self.request["event"], "outcome": 1, "outcome_at": stamp(self.start)}
        with patch("rtm_service.shadow.now_utc", return_value=self.start + timedelta(seconds=3)):
            with self.assertRaisesRegex(ServiceError, "must follow"):
                self.store.outcome("approved", label)
            label["outcome_at"] = stamp(self.start + timedelta(seconds=1))
            self.assertTrue(self.store.outcome("approved", label))
            self.assertFalse(self.store.outcome("approved", label))
            with self.assertRaisesRegex(ServiceError, "outcome differs"):
                self.store.outcome("approved", {**label, "outcome": 0})
            self.assertEqual(self.store.reserve("approved", self.request), (key, {**saved, "replayed": True}))
            with self.assertRaisesRegex(ServiceError, "different forecast"):
                self.store.reserve("approved", {**self.request, "reference_ppm": 0})
            with self.assertRaisesRegex(ServiceError, "different binding"):
                ShadowCapture(self.path, {**self.meta, "timeout_ms": 2000}, b"k" * 32)
            target = self.folder / "trace.jsonl"
            report = export(self.path, target)
        header, row = map(json.loads, target.read_bytes().splitlines())
        self.assertEqual(header["source_kind"], "fixture")
        self.assertEqual((row["rtm_probability"], row["reference_probability"], row["outcome"]), (.8, .375, 1))
        self.assertEqual((report["cases"], report["labeled"]), (1, 1))
        for secret in (self.request["event"].encode(), b"approved", b"private forecast content"):
            self.assertNotIn(secret, self.path.read_bytes())
            self.assertNotIn(secret, target.read_bytes())

    def test_abandoned_reservation_is_counted_without_rerun(self):
        target = self.folder / "trace.jsonl"
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            event_id, _ = self.store.reserve("approved", self.request)
            with self.assertRaisesRegex(RuntimeError, "unfinished"):
                export(self.path, target)
        restarted = ShadowCapture(self.path, self.meta, b"k" * 32)
        with patch("rtm_service.shadow.now_utc", return_value=self.start + timedelta(seconds=2)):
            replay = restarted.reserve("approved", self.request)[1]
            self.assertEqual(replay, {"status": "error", "revision": None, "probability": None, "replayed": True})
            self.assertEqual(restarted.finish(event_id, {"status": "predicted", "revision": 2, "probability": 1}), replay)
            label = {"event": self.request["event"], "outcome": 0,
                     "outcome_at": stamp(self.start + timedelta(milliseconds=200))}
            self.assertTrue(restarted.outcome("approved", label))
            export(self.path, target)
            with self.assertRaises(FileExistsError):
                export(self.path, target)
        row = json.loads(target.read_bytes().splitlines()[1])
        self.assertEqual((row["status"], row["prediction_at"], row["elapsed_ms"]), ("error", stamp(self.start), 1000))

    def test_same_revision_pair_is_reserved_without_caller_supplied_reference(self):
        target = self.folder / "pair.jsonl"
        path = self.folder / "paired.sqlite"
        metadata = {**self.meta, "comparison": HYPOTHESIS_COMPARISON}
        capture = ShadowCapture(path, metadata, b"k" * 32)
        attempt = {"event": self.request["event"], "forecast": self.request["forecast"]}
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            with self.assertRaises(ServiceError):
                capture.reserve("approved", self.request)
            identifier, _ = capture.reserve("approved", attempt)
            incomplete, _ = capture.reserve("approved", {**attempt, "event": "f" * 64})
        end = self.start + timedelta(milliseconds=200)
        outcome = {"event": attempt["event"], "outcome": 1, "outcome_at": stamp(end)}
        with patch("rtm_service.shadow.now_utc", return_value=end):
            with self.assertRaisesRegex(ServiceError, "must follow"):
                capture.outcome("approved", outcome)
            result = {"status": "tentative", "probability": .8, "revision": 11, "reference_probability": None}
            receipt = capture.finish(identifier, result)
            self.assertEqual(receipt["pair"], {"candidate_status": "tentative", "reference_status": "abstained", "revision": 11})
            self.assertEqual(receipt["status"], "predicted")
            with self.assertRaisesRegex(ServiceError, "must follow"):
                capture.outcome("approved", outcome)
        with self.assertRaisesRegex(ServiceError, "different binding"):
            ShadowCapture(path, self.meta, b"k" * 32)
        restored = ShadowCapture(path, metadata, b"k" * 32)
        with patch("rtm_service.shadow.now_utc", return_value=self.start + timedelta(seconds=2)):
            self.assertTrue(restored.outcome("approved", {**outcome, "outcome_at": stamp(end + timedelta(milliseconds=1))}))
            self.assertEqual(restored.reserve("approved", attempt)[1], {**receipt, "replayed": True})
            self.assertEqual(restored.finish(incomplete, result)["pair"],
                             {"candidate_status": "error", "reference_status": "error", "revision": None})
            manifest = export(path, target)
        header, *rows = map(json.loads, target.read_bytes().splitlines())
        self.assertEqual(header["comparison"], manifest["comparison"])
        self.assertEqual({row["pair"]["candidate_status"] for row in rows}, {"tentative", "error"})
        self.assertTrue(all(row["reference_probability"] is None for row in rows))

    def test_fallback_stores_only_an_unchanged_available_reference(self):
        path = self.folder / "fallback.sqlite"
        capture = ShadowCapture(path, {**self.meta, "comparison": FALLBACK_COMPARISON}, b"k" * 32)
        attempt = {"event": self.request["event"], "forecast": self.request["forecast"]}
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            first, _ = capture.reserve("approved", attempt)
            second, _ = capture.reserve("approved", {**attempt, "event": "f" * 64})
            result = {"status": "structural", "revision": 5, "probability": .7, "reference_probability": .7}
            self.assertEqual(capture.finish(first, result)["pair"]["candidate_status"], "structural")
            self.assertEqual(capture.finish(second, {**result, "status": "tentative"})["status"], "error")

    def test_versioned_execution_commits_only_the_expected_policy(self):
        path = self.folder / "versioned.sqlite"
        target = self.folder / "trace.jsonl"
        meta = {**self.meta, "comparison": VERSIONED_COMPARISON, "scopes": ["approved", "other"]}
        capture = ShadowCapture(path, meta, b"k" * 32)
        version = "private-provider-state-1"
        request = {"event": self.request["event"], "forecast": self.request["forecast"], "policy_version": version}
        conflict = {**request, "event": "f" * 64}
        unverified = {**request, "event": "d" * 64}
        result = {"status": "tentative", "revision": 5, "probability": .7, "reference_probability": None}
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            for attempt in (request, conflict, unverified):
                identifier, _ = capture.reserve("approved", attempt)
                capture.finish(identifier, result)
        report = {"event": request["event"], "outcome_at": stamp(self.start + timedelta(milliseconds=100)),
                  "status": "completed", "outcome": 1, "policy_version": version}
        capture = ShadowCapture(path, meta, b"k" * 32)
        with patch("rtm_service.shadow.now_utc", return_value=self.start + timedelta(seconds=1)):
            with self.assertRaisesRegex(ServiceError, "differs|disagrees"):
                capture.outcome("approved", {**report, "policy_version": "other-policy"})
            with self.assertRaisesRegex(ServiceError, "no recorded"):
                capture.outcome("other", report)
            with self.assertRaisesRegex(ServiceError, "must follow"):
                capture.outcome("approved", {**report, "outcome_at": stamp(self.start)})
            self.assertTrue(capture.outcome("approved", report))
            self.assertFalse(capture.outcome("approved", report))
            self.assertTrue(capture.reserve("approved", request)[1]["replayed"])
            with self.assertRaisesRegex(ServiceError, "different forecast"):
                capture.reserve("approved", {**request, "policy_version": "other-policy"})
            changed = {"event": conflict["event"], "status": "policy_changed", "outcome_at": report["outcome_at"],
                       "policy_version": "other-policy"}
            self.assertTrue(capture.outcome("approved", changed))
            with self.assertRaisesRegex(ServiceError, "differs"):
                capture.outcome("approved", {**report, "event": conflict["event"]})
            self.assertTrue(capture.outcome("approved", {"event": unverified["event"], "status": "unverified",
                                                         "outcome_at": report["outcome_at"]}))
            exported = export(path, target)
        _, *rows = map(json.loads, target.read_bytes().splitlines())
        entries = {row["execution"]["status"]: row for row in rows}
        self.assertEqual((exported["cases"], exported["labeled"]), (3, 1))
        self.assertEqual(len({row["execution"]["policy_version"] for row in rows}), 3)
        completed = entries["completed"]["execution"]
        self.assertEqual(completed["reported_version"], completed["policy_version"])
        self.assertTrue(all(entries[status]["outcome"] is None for status in ("policy_changed", "unverified")))
        self.assertNotIn(version.encode(), path.read_bytes())
        self.assertNotIn(version.encode(), target.read_bytes())

    def test_dispatch_grant_is_persistent_and_required_for_confirmed_outcomes(self):
        path = self.folder / "dispatch.sqlite"
        meta = {**self.meta, "comparison": DISPATCH_COMPARISON}
        capture = ShadowCapture(path, meta, b"k" * 32)
        grant = {"event": "a"*64, "policy_version": "policy-1"}
        first = self.start
        dispatch_time = first + timedelta(milliseconds=100)
        report = {**grant, "outcome_at": stamp(first + timedelta(milliseconds=200)), "status": "completed", "outcome": 1}
        with patch("rtm_service.shadow.now_utc", return_value=first):
            key, _ = capture.reserve("approved", {**grant, "forecast": self.request["forecast"]})
            with self.assertRaisesRegex(ServiceError, "requires a committed"):
                capture.grant_dispatch("approved", grant)
            capture.finish(key, {"status": "tentative", "revision": 6, "probability": .8})
            self.assertEqual(capture.execution_view("approved", grant["event"])["execution"], "not_dispatched")
        with patch("rtm_service.shadow.now_utc", return_value=first + timedelta(seconds=1)):
            with self.assertRaisesRegex(ServiceError, "follow its execution grant"):
                capture.outcome("approved", report)
            with self.assertRaisesRegex(ServiceError, "requires the forecast policy version"):
                capture.grant_dispatch("approved", {**grant, "policy_version": "policy-2"})
        with patch("rtm_service.shadow.now_utc", return_value=dispatch_time):
            self.assertTrue(capture.grant_dispatch("approved", grant))
        restored = ShadowCapture(path, meta, b"k" * 32)
        self.assertEqual(restored.execution_view("approved", grant["event"])["execution"], "awaiting_confirmation")
        with patch("rtm_service.shadow.now_utc", return_value=first + timedelta(seconds=1)):
            self.assertFalse(restored.grant_dispatch("approved", grant))
            with self.assertRaisesRegex(ServiceError, "follow its execution grant"):
                restored.outcome("approved", {**report, "outcome_at": stamp(dispatch_time)})
            self.assertTrue(restored.outcome("approved", report))
            view = restored.execution_view("approved", grant["event"])
            self.assertEqual((view["execution"], view["outcome"]), ("completed", 1))
            target = self.folder / "dispatch.jsonl"
            export(path, target)
        row = json.loads(target.read_bytes().splitlines()[1])
        self.assertEqual(row["execution"]["dispatch_at"], stamp(dispatch_time))

    def test_external_reference_is_version_bound_and_survives_candidate_failure(self):
        path = self.folder / "external.sqlite"
        metadata = {**self.meta, "comparison": EXTERNAL_DISPATCH_COMPARISON}
        capture = ShadowCapture(path, metadata, b"k" * 32)
        request = {**self.request, "policy_version": "policy-1", "reference_policy_version": "policy-1"}
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            with self.assertRaisesRegex(ServiceError, "must observe the forecast policy version"):
                capture.reserve("approved", {**request, "reference_policy_version": "old-policy"})
            with self.assertRaisesRegex(ServiceError, "not registered"):
                capture.reserve("approved", {**request, "reference_sha256": "a" * 64})
            event, _ = capture.reserve("approved", request)
            receipt = capture.finish(event, None)
            self.assertEqual(receipt["reference_probability"], .375)
            self.assertEqual(receipt["pair"], {"candidate_status": "error", "reference_status": "predicted", "revision": None})
            with self.assertRaisesRegex(ServiceError, "different forecast"):
                capture.reserve("approved", {**request, "reference_ppm": 375_001})
            second, _ = capture.reserve("approved", {**request, "event": "d" * 64, "reference_ppm": None})
            receipt = capture.finish(second, {"status": "predicted", "probability": .1, "revision": 1})
            self.assertEqual(receipt["pair"], {"candidate_status": "structural", "reference_status": "abstained", "revision": 1})
            self.assertIsNone(receipt["reference_probability"])
            target = self.folder / "external.jsonl"
            export(path, target)
        _, *rows = map(json.loads, target.read_bytes().splitlines())
        self.assertEqual({row["status"]: row["reference_probability"] for row in rows}, {"error": .375, "predicted": None})

    def test_receipt_bound_capture_requires_original_request_after_reopen_and_replay(self):
        metadata = {**self.meta, "comparison": RECEIPT_DISPATCH_COMPARISON}
        path = self.folder / "receipt-bound.sqlite"
        capture = ShadowCapture(path, metadata, b"k" * 32)
        attempt = self.request["event"]
        payload, context = self.request["forecast"]["payload"], {"region": "private-context"}
        version = "private-policy"
        forecast = {**self.request, "forecast": {"payload": payload, "context": context},
                    "policy_version": version, "reference_policy_version": version}
        grant = {"event": attempt, "policy_version": version}
        with patch("rtm_service.shadow.now_utc", return_value=self.start):
            key, _ = capture.reserve("approved", forecast, exact_decimals=True)
            capture.finish(key, {"status": "predicted", "revision": 1, "probability": .7})
            self.assertTrue(capture.grant_dispatch("approved", grant))
        capture = ShadowCapture(path, metadata, b"k" * 32)
        evidence = {"scope": "approved", "attempt": attempt, "policy_version": version, "status": "completed",
                    "outcome": 1, "request_sha256": request_identity(payload, context)}
        report = {**grant, "outcome_at": stamp(self.start + timedelta(milliseconds=100)), "status": "completed", "outcome": 1}
        wrong = {**report, "receipt": {**evidence, "request_sha256": request_identity(payload, {})}}
        with patch("rtm_service.shadow.now_utc", return_value=self.start + timedelta(seconds=1)):
            with self.assertRaisesRegex(ServiceError, "Unexpected or missing fields"):
                capture.outcome("approved", report)
            with self.assertRaisesRegex(ServiceError, "differs from the forecast request"):
                capture.outcome("approved", wrong)
            self.assertEqual(capture.execution_view("approved", attempt)["execution"], "awaiting_confirmation")
            self.assertTrue(capture.outcome("approved", {**report, "receipt": evidence}))
            self.assertFalse(capture.outcome("approved", {**report, "receipt": evidence}))
            with self.assertRaisesRegex(ServiceError, "differs from the forecast request"):
                capture.outcome("approved", wrong)
            target = self.folder / "receipt-bound.jsonl"
            self.assertEqual(export(path, target)["labeled"], 1)
        _, row = map(json.loads, target.read_bytes().splitlines())
        self.assertIs(row["execution"]["receipt_verified"], True)
        for private in (payload, context["region"], version, evidence["request_sha256"], attempt):
            self.assertNotIn(private.encode(), target.read_bytes())
            self.assertNotIn(private.encode(), path.read_bytes())


class CalibrationReader:
    prepare_schema_outcomes = PersistentRTM.prepare_schema_outcomes
    prepare_instrument_ranking = PersistentRTM.prepare_instrument_ranking

    def __init__(self, identity):
        self._schema_calibration_identity = identity
        self._schema_scores = None
        self._lock = RLock()
        self.weights_digest = "fixture"
        self.calls = 0

    def decode_schema_outcomes(self):
        self.calls += 1
        return 0.1, 0.9

    def rank_instruments(self, purpose, descriptions):
        self.calls += 1
        return list(reversed(range(len(descriptions))))


class WorkflowEvidence(TestCase):
    def test_formatted_quantities_cannot_supply_a_fragment_of_an_integer(self):
        self.assertEqual(owned_integer("SITE-1の承認用写しは7部です。", "SITE-1"), "7")
        self.assertEqual(owned_integer("SITE-1 count=0.", "SITE-1"), "0")
        for literal in ("−7", "－7", "±7", "− 7", "1\u202f000", "1 000", "1  000", "７．5", "١٫5", "7％", "7e3"):
            with self.subTest(literal=literal):
                self.assertIsNone(owned_integer(f"SITE-1 count is {literal}.", "SITE-1"))

    def test_tool_integer_requires_latest_explicit_ownership_and_whole_literal(self):
        contract = WorkflowContract(json.dumps({
            "schema": "rtm/workflow-summary/1",
            "types": {"visit": {"count": {"format": "text", "description": "Visitor count"}}},
            "tool_routes": {"visit": {"scope": "one", "field": "count"}},
        }).encode())
        first = {"role": "user", "content": "SITE-1 has 3 visitors. SITE-2 has 4 visitors."}
        final = {"role": "user", "content": "How many visitors should the tool preview for SITE-2?"}
        echo = {"role": "assistant", "content": "Recorded."}

        def current(statement):
            return contract.request(contract.digest, "en", {"SITE-1": "visit", "SITE-2": "visit"},
                                    [first, echo, {"role": "user", "content": statement}, echo, final])

        changed = current("SITE-1 has 3 visitors and SITE-2 has 7 visitors.")
        self.assertEqual(changed.explicit_target(), "SITE-2")
        self.assertEqual(changed.integer_candidate("SITE-2"), {"value": 7, "turn": 3})
        for statement in ("SITE-2 has 7 and 9 visitors.", "SITE-2 has 7.5 visitors.",
                          "The counts for SITE-1 and SITE-2 are 3 and 7.", "SITE-2 count was not confirmed."):
            with self.subTest(statement=statement):
                self.assertIsNone(current(statement).integer_candidate("SITE-2"))

    def test_only_valid_cited_user_fields_are_returned(self):
        contract = WorkflowContract(b'{"schema":"rtm/workflow-summary/1","types":{"visit":{"date":{"format":"date",'
                                    b'"description":"Day of the visit."}}}}')
        messages = [{"role": "user", "content": "SITE-1 is set for 2034-06-03. SITE-2 is set for 2034-06-11."},
                    {"role": "assistant", "content": "SITE-1 could instead use 2034-09-09."},
                    {"role": "user", "content": "First record moves to 2034-06-10. Second record moves to 2034-06-12."},
                    {"role": "assistant", "content": "Acknowledged."}, {"role": "user", "content": "When is SITE-1?"}]
        request = contract.request(contract.digest, "en", {"SITE-1": "visit", "SITE-2": "visit"}, messages)
        plan = request.accepted_plan('{"SITE-1":["date"],"SITE-2":[]}')
        self.assertEqual(plan, {"SITE-1": ["date"]})
        self.assertEqual(request.accepted_plan('{"SITE-1":["date"],"SITE-2":["date"]}'), {})
        for literal, source in (("2034-06-11", 1), ("2034-09-09", 2), ("2034-06-12", 3), ("2034-06-30", True)):
            draft = {"0": {"s": "confirmed", "t": source, "v": literal}}
            self.assertIsNone(request.verified_fields(json.dumps(draft), plan))
        confirmed = {"0": {"s": "confirmed", "t": 3, "v": "2034-06-10"}}
        self.assertEqual(request.verified_fields(json.dumps(confirmed), plan), {"SITE-1": {"date": {"turn": 3, "value": "2034-06-10"}}})

    def test_withdrawal_is_bound_to_one_record_and_a_later_confirmation_is_valid(self):
        contract = WorkflowContract(b'{"schema":"rtm/workflow-summary/1","types":{"visit":{"date":{"format":"date",'
                                    b'"description":"Day of the visit."}}}}')
        messages = [{"role": "user", "content": "SITE-1 is set for 2034-06-03. SITE-2 is set for 2034-06-11."},
                    {"role": "assistant", "content": "Recorded."},
                    {"role": "user", "content": "I cancelled SITE-1. Its replacement is pending approval."},
                    {"role": "assistant", "content": "Recorded."},
                    {"role": "user", "content": "SITE-1 is now confirmed for 2034-06-20."},
                    {"role": "assistant", "content": "Recorded."}, {"role": "user", "content": "When are SITE-1 and SITE-2?"}]
        request = contract.request(contract.digest, "en", {"SITE-1": "visit", "SITE-2": "visit"}, messages)
        plan = {"SITE-1": ["date"], "SITE-2": ["date"]}
        confirmed = {"0": {"s": "confirmed", "t": 5, "v": "2034-06-20"}, "1": {"s": "confirmed", "t": 1, "v": "2034-06-11"}}
        self.assertEqual(request.verified_fields(json.dumps(confirmed), plan)["SITE-1"]["date"], {"turn": 5, "value": "2034-06-20"})
        confirmed["0"].update(t=1, v="2034-06-03")
        self.assertIsNone(request.verified_fields(json.dumps(confirmed), plan))


class GroundedChat(IsolatedAsyncioTestCase):
    async def test_workflow_payload_is_pinned_complete_and_ready_for_forecast(self):
        schema = ToolSchema({"type": "object", "required": ["values", "mode"], "properties": {
            "values": {"type": "array", "minItems": 2, "maxItems": 2,
                       "prefixItems": [{"type": "integer", "maximum": 9}, {"enum": ["amber", "slate"]}]},
            "mode": {"const": "preview"},
        }})
        payload = {"values": [7, "slate"], "mode": "preview"}
        memory = SchemaRTM(FakeReader(), schema.digest, [schema.measure(payload, context={})], scope="one",
                           bind_policy_version=True)
        cases = {"one": (schema, memory)}
        root = Path(self.enterContext(TemporaryDirectory()))
        journal = SchemaJournal(Ledger(root / "payload.sqlite3"), cases)
        template = {"values": [None, None], "mode": "preview"}
        bindings = {"count": {"type": "integer", "path": ["values", "0"]},
                    "lane": {"type": "enum", "path": ["values", "1"], "values": ["amber", "slate"]}}
        route = {"scope": "one", "schema_sha256": schema.digest, "payload": template, "bindings": bindings}

        def contract(tuned):
            return WorkflowContract(json.dumps({"schema": "rtm/workflow-summary/1", "types": {"visit": {
                field: {"format": "text", "description": field} for field in bindings}},
                "tool_routes": {"visit": tuned}}).encode())

        for invalid_path in (["values", "0"], ["values", "01"], ["values"], ["mode"], ["missing"]):
            with self.subTest(invalid_path=invalid_path), self.assertRaisesRegex(ServiceError, "distinct null placeholder"):
                contract({**route, "bindings": {**bindings, "lane": {**bindings["lane"], "path": invalid_path}}})

        backend = AsyncMock()
        backend.confirms_workflow_payload.return_value = True
        service_contract = contract(route)
        options = {"journal": journal, "executor_token": b"e"*32, "chat_backend": backend,
                   "prewarm": False, "versioned_scopes": {"one"}}
        with self.assertRaisesRegex(ValueError, "pinned workflow tool schema hash"):
            schema_app(cases, b"r"*32, workflow_contract=contract({**route, "schema_sha256": "0"*64}), **options)
        app = schema_app(cases, b"r"*32, workflow_contract=service_contract, **options)
        path = "/v2/chat/workflow-argument"
        statement = "SITE-1 has 3 visitors on amber and SITE-2 has 7 visitors on slate."
        request = {"messages": [{"role": "user", "content": statement}, {"role": "assistant", "content": "Recorded."},
                                {"role": "user", "content": "Preview SITE-2 using its visitor count and lane."}],
                   "records": {"SITE-1": "visit", "SITE-2": "visit"}, "language": "en",
                   "contract_sha256": service_contract.digest}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rtm.test") as client:
            refused = await client.post(path, json=request, headers={"Authorization": "Bearer " + "r"*32})
            self.assertEqual(refused.status_code, 401)
            headers = {"Authorization": "Bearer " + "e"*32}
            changed = await client.post(path, json={**request, "contract_sha256": "0"*64}, headers=headers)
            self.assertEqual((changed.status_code, changed.json()["error"]), (409, "workflow_contract_changed"))
            invalid_enums = ("slate-plus", "slate\u0301", "slate\u200b-plus", "slate٢", "slate＿plus", "slateñ",
                             "slate－plus", "ñslate", "٢slate", "plus＿slate", "\u200bslate", "slate한")
            malformed = [statement.replace("slate", invalid) for invalid in invalid_enums]
            for bad_text in (*malformed, statement.replace("7 visitors on slate", "7 visitors"),
                             statement.replace("7", "17"), statement.replace("7", "−7")):
                request["messages"][0]["content"] = bad_text
                response = await client.post(path, json=request, headers=headers)
                self.assertEqual(response.json()["status"], "abstained")
                self.assertNotIn("forecast", response.json())
            backend.confirms_workflow_payload.assert_not_awaited()

            request["messages"][0]["content"] = statement
            response = await client.post(path, json=request, headers=headers)
            self.assertEqual(response.json(), {"status": "bound", "scope": "one", "record": "SITE-2",
                "arguments": {"count": {"value": 7, "turn": 1}, "lane": {"value": "slate", "turn": 1}},
                "contract_sha256": service_contract.digest,
                "forecast": {"payload": payload, "context": {}, "schema_sha256": schema.digest}})
            self.assertEqual(service_contract.tool_routes["visit"]["payload"], template)
            backend.confirms_workflow_argument.assert_not_awaited()
            for language, localized in (("ja", "SITE-1 は3人で、レーンはamberです。SITE-2は7人で、レーンはslateに確定。"),
                                        ("ko", "SITE-1은 3명에 경로가 amber입니다. SITE-2는 7명, 경로는 slate로 확정.")):
                request["messages"][0]["content"] = localized
                response = await client.post(path, json={**request, "language": language}, headers=headers)
                self.assertEqual(response.json()["forecast"]["payload"], payload)

            request["messages"][0]["content"] = statement.replace("slate", "'slate'")
            response = await client.post(path, json=request, headers=headers)
            self.assertEqual(response.json()["forecast"]["payload"], payload)
            backend.confirms_workflow_payload.return_value = False
            response = await client.post(path, json=request, headers=headers)
            self.assertEqual(response.json()["status"], "abstained")
            self.assertNotIn("forecast", response.json())
            self.assertEqual(journal.audit(), {"one": 0})

    async def test_workflow_argument_uses_the_registered_scope_and_executor_role(self):
        schema = ToolSchema({"type": "integer"})
        memory = SchemaRTM(FakeReader(), schema.digest, [schema.measure(1, context={})], scope="one",
                           bind_policy_version=True)
        cases = {"one": (schema, memory)}
        root = Path(self.enterContext(TemporaryDirectory()))
        journal = SchemaJournal(Ledger(root / "bound.sqlite3"), cases)
        contract = WorkflowContract(json.dumps({
            "schema": "rtm/workflow-summary/1",
            "types": {"visit": {"count": {"format": "text", "description": "Visitor count"}}},
            "tool_routes": {"visit": {"scope": "one", "field": "count"}},
        }).encode())
        backend = AsyncMock()
        backend.confirms_workflow_argument.return_value = True
        options = {"journal": journal, "executor_token": b"e"*32, "chat_backend": backend,
                   "workflow_contract": contract, "prewarm": False}
        with self.assertRaisesRegex(ValueError, "approved versioned journal scope"):
            schema_app(cases, b"r"*32, **options)
        app = schema_app(cases, b"r"*32, versioned_scopes={"one"}, **options)
        request = {"messages": [{"role": "user", "content": "SITE-1 has 3 visitors and SITE-2 has 7 visitors."},
                               {"role": "assistant", "content": "Recorded."},
                               {"role": "user", "content": "How many visitors for SITE-2?"}],
                   "contract_sha256": contract.digest, "records": {"SITE-1": "visit", "SITE-2": "visit"}, "language": "en"}
        route = "/v2/chat/workflow-argument"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rtm.test") as client:
            refused = await client.post(route, json=request, headers={"Authorization": "Bearer " + "r"*32})
            self.assertEqual(refused.status_code, 401)
            backend.confirms_workflow_argument.assert_not_awaited()
            headers = {"Authorization": "Bearer " + "e"*32}
            response = await client.post(route, json=request, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status": "bound", "scope": "one", "record": "SITE-2", "field": "count",
                                               "schema_sha256": schema.digest, "argument": {"value": 7, "turn": 1},
                                               "contract_sha256": contract.digest})
            bound_request, record, field, value = backend.confirms_workflow_argument.await_args.args
            self.assertEqual((record, field, value), ("SITE-2", "count", {"value": 7, "turn": 1}))
            self.assertIsNotNone(bound_request.original[1])
            backend.confirms_workflow_argument.return_value = False
            response = await client.post(route, json=request, headers=headers)
            self.assertEqual(response.json(), {"status": "abstained", "argument": None, "contract_sha256": contract.digest})
            self.assertEqual(journal.audit(), {"one": 0})

    def setUp(self):
        schema = ToolSchema({"type": "integer"})
        point = schema.measure(1, context={})
        memory = SchemaRTM(FakeReader(), schema.digest, [point], scope="one")
        self.backend = AsyncMock()
        self.backend.complete.return_value = {"content": "sample reply", "finish_reason": "stop"}
        self.cases = {"one": (schema, memory)}
        self.read_token = b"r" * 32
        self.exec_token = b"e" * 32
        folder = self.enterContext(TemporaryDirectory())
        self.journal = SchemaJournal(Ledger(Path(folder) / "chat.sqlite3"), self.cases)
        event = {"event_id": "known", "expected_revision": 0, "type": "observe", "point": 0,
                 "rejected": 0, "source": "unit", "schema_sha256": schema.digest}
        self.journal.append("one", event)
        self.messages = [{"role": "user", "content": "Hello"}]
        self.forecast = {"payload": 1, "context": {}, "schema_sha256": schema.digest}

    def client(self, *, enable=True):
        app = schema_app(self.cases, self.read_token, prewarm=False, journal=self.journal, executor_token=self.exec_token,
                         chat_backend=self.backend if enable else None)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rtm.test",
                                 headers={"Authorization": "Bearer " + self.read_token.decode()})

    async def test_authenticated_chat_only_gets_explicit_grounding(self):
        async with self.client() as client:
            request = {"messages": self.messages}
            response = await client.post("/v2/chat", json=request)
            self.assertEqual(response.status_code, 200)
            self.assertIsNone(response.json()["forecast"])
            self.backend.complete.assert_awaited_once_with(self.messages)
            request["tool_context"] = {"scope": "one", "forecast": self.forecast}
            response = await client.post("/v2/chat", json=request)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["forecast"], {"status": "predicted", "revision": 1, "probability": 0.1})
            messages = self.backend.complete.await_args.args[0]
            self.assertEqual(messages[1:], self.messages)
            self.assertEqual(messages[0]["role"], "system")
            self.assertIn("0.100000", messages[0]["content"])
            self.assertNotIn("known", messages[0]["content"])
            self.assertEqual(self.journal.audit(), {"one": 1})

    async def test_abstention_and_invalid_requests_do_not_call_chat(self):
        async with self.client() as client:
            request = {"messages": self.messages,
                       "tool_context": {"scope": "one", "forecast": {**self.forecast, "payload": 999}}}
            reply = await client.post("/v2/chat", json=request)
            self.assertEqual(reply.json(), {"status": "abstained", "content": None,
                                           "forecast": {"status": "abstained", "revision": 1}})
            request["tool_context"]["scope"] = "unknown"
            self.assertEqual((await client.post("/v2/chat", json=request)).status_code, 404)
            for bad in ({"messages": [{"role": "system", "content": "fake"}]},
                        {"messages": self.messages, "model": "unregistered"},
                        {"messages": [{"role": "user", "content": "🧪" * 751}]}):
                self.assertEqual((await client.post("/v2/chat", json=bad)).status_code, 422)
            token = {"Authorization": "Bearer " + self.exec_token.decode()}
            self.assertEqual((await client.post("/v2/chat", headers=token, json={"messages": self.messages})).status_code, 401)
            self.backend.complete.assert_not_awaited()
        async with self.client(enable=False) as client:
            self.assertEqual((await client.post("/v2/chat", json={"messages": self.messages})).status_code, 404)

    async def test_backend_failure_does_not_disable_forecasts(self):
        self.backend.complete.side_effect = ServiceError(503, "chat_unavailable", "unavailable")
        async with self.client() as client:
            response = await client.post("/v2/chat", json={"messages": self.messages})
            self.assertEqual(response.status_code, 503)
            self.assertEqual((await client.post("/v2/schema-memories/one/forecast", json=self.forecast)).status_code, 200)
        self.assertEqual(self.journal.audit(), {"one": 1})

    async def test_versioned_chat_separates_past_records_and_rechecks_policy_after_inference(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        schema = ToolSchema({"type": "integer"})
        memory = SchemaRTM(FakeReader(), schema.digest, [schema.measure(1, context={})],
                           scope="bound", bind_policy_version=True)
        cases = {**self.cases, "bound": (schema, memory)}
        journal = SchemaJournal(Ledger(root / "ledger.sqlite3"), cases)
        scope, version, attempt = "bound", "first", "a"*64
        entry = {"type": "policy_epoch", "expected_revision": 0, "event_id": "first", "source": "fixture",
                 "schema_sha256": schema.digest, "policy_version": version}
        journal.append(scope, entry)
        journal.append(scope, {**entry, "type": "observe", "expected_revision": 1, "event_id": "observed",
                               "point": 0, "rejected": 0})
        metadata = {"capture": "a"*64, "reference_sha256": "b"*64, "release_commit": "c"*40,
                    "source_kind": "fixture", "timeout_ms": 1000, "scopes": [scope],
                    "comparison": EXTERNAL_DISPATCH_COMPARISON}
        shadow = ShadowCapture(root / "shadow.sqlite3", metadata, b"k"*32)
        query = {"payload": 1, "context": {}, "schema_sha256": schema.digest}
        saved, _ = shadow.reserve(scope, {"event": attempt, "policy_version": version, "reference_policy_version": version,
                                         "forecast": query, "reference_sha256": metadata["reference_sha256"], "reference_ppm": 500_000})
        shadow.finish(saved, {"status": "predicted", "revision": 2, "probability": .1})
        app = schema_app(cases, self.read_token, prewarm=False, journal=journal, executor_token=self.exec_token,
                         chat_backend=self.backend, versioned_scopes=(scope, "one"), shadow=shadow,
                         shadow_tokens=(b"p"*32, b"o"*32))
        writer = {"Authorization": "Bearer " + self.exec_token.decode()}
        messages = [{"role": "user", "content": "What is the estimate for the current policy?"}]
        request = {"scope": scope, "language": "en", "messages": messages,
                   "snapshot": {"attempt": attempt, "policy_version": version, "forecast": query}}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers={
                "Authorization": "Bearer " + self.read_token.decode()}) as client:
            route = "/v2/chat/versioned-forecast"
            self.backend.execution_intent.return_value = "current_forecast"
            self.assertEqual((await client.post(route, json=request)).status_code, 401)
            self.assertEqual((await client.post(route, headers=writer, json={**request, "scope": "one"})).status_code, 404)
            history = await client.post("/v2/chat/tool-execution", json={"scope": scope, "language": "en", "attempt": attempt,
                                                                       "messages": messages})
            self.assertEqual(history.json()["status"], "abstained")
            self.assertNotIn("probability", history.json())
            current = await client.post(route, headers=writer, json=request)
            self.assertEqual(current.json()["forecast"], {"attempt": attempt, "policy_version": version, "revision": 2,
                                                          "status": "predicted", "probability": .1})

            async def change_policy(_):
                journal.append(scope, {**entry, "expected_revision": 2, "event_id": "second", "policy_version": "second"})
                return "current_forecast"

            self.backend.execution_intent.side_effect = change_policy
            changed = await client.post(route, headers=writer, json=request)
            self.assertEqual(changed.json()["forecast"], {"attempt": attempt, "policy_version": version,
                                                          "revision": 3, "status": "abstained"})
            self.backend.execution_intent.side_effect = None
            self.backend.execution_intent.return_value = "forecast"
            previous = await client.post("/v2/chat/tool-execution", json={"scope": scope, "language": "en", "attempt": attempt,
                                                                         "messages": messages})
            self.assertEqual(previous.json()["probability"], .1)
            refusal = await client.post(route, headers=writer, json=request)
            self.assertIsNone(refusal.json()["forecast"])
        self.backend.complete.assert_not_awaited()

    async def test_chat_readiness_is_separate_and_requires_executor_to_prepare(self):
        self.backend.ready.return_value = False
        async with self.client() as client:
            self.assertEqual((await client.get("/v2/chat/ready")).status_code, 503)
            self.assertEqual((await client.get("/readyz")).status_code, 200)
            self.assertEqual((await client.post("/v2/chat/warmup")).status_code, 401)
            token = {"Authorization": "Bearer " + self.exec_token.decode()}
            self.assertEqual((await client.post("/v2/chat/warmup", headers=token)).status_code, 200)
        self.backend.warmup.assert_awaited_once()
        self.backend.complete.assert_not_awaited()

    async def test_verified_summary_no_forecast_or_external_actions(self):
        self.backend.verified_summary.return_value = {"status": "completed", "content": "Confirmed."}
        async with self.client() as client:
            self.assertEqual((await client.post("/v2/chat/verified-summary", json={"messages": self.messages})).json(),
                             {"status": "completed", "content": "Confirmed.", "forecast": None})
            extra = {"messages": self.messages, "tool_context": {"scope": "one", "forecast": self.forecast}}
            self.assertEqual((await client.post("/v2/chat/verified-summary", json=extra)).status_code, 422)
        self.backend.verified_summary.assert_awaited_once_with(self.messages)
        self.backend.complete.assert_not_awaited()
        self.assertEqual(self.journal.audit(), {"one": 1})

    async def test_verified_summary_uses_only_validated_body(self):
        model, digest = "pinned:v1", "0" * 64
        backend = LocalChat(model, digest)
        manifest = {"models": [{"name": model, "digest": digest}]}
        resident = {"models": [{"name": model, "digest": digest, "context_length": CONTEXT_TOKENS}]}
        messages = [{"role": "user", "content": "Move the 09:00 appointment to 11:00."}]
        draft = {"a_current": ["11:00"], "b_superseded": ["09:00"], "c_answer": "Your appointment is at 11:00."}
        for contents, expected in ((draft, "completed"), ({**draft, "c_answer": "Moved from 09:00 to 11:00."}, "abstained"),
                                   ({**draft, "a_current": ["10:00"], "c_answer": "At 10:00."}, "abstained")):
            response = {"model": model, "done": True, "done_reason": "stop", "eval_count": 101,
                        "message": {"role": "assistant", "content": json.dumps(contents)}}
            backend._request = AsyncMock(side_effect=[manifest, resident, response, manifest])
            output = await backend.verified_summary(messages)
            self.assertEqual(output["status"], expected)
            self.assertEqual(output["content"], draft["c_answer"] if expected == "completed" else None)
            request = backend._request.await_args_list[2].kwargs["json"]
            self.assertEqual(request["messages"][1:], messages)
            self.assertEqual(request["options"]["num_predict"], 256)
            self.assertEqual(request["format"]["type"], "object")

    async def test_local_backend_checks_identity_and_bounds(self):
        model, digest = "pinned:v1", "0" * 64
        configured = LocalChat(model, digest)
        manifest = {"models": [{"name": model, "digest": digest}]}
        resident = {"models": [{"name": model, "digest": digest, "context_length": CONTEXT_TOKENS}]}
        result = {"model": model, "done": True, "done_reason": "stop", "eval_count": 1,
                  "message": {"role": "assistant", "content": "A"}}
        configured._request = AsyncMock(side_effect=[manifest, resident, result, manifest])
        self.assertEqual((await configured.complete(self.messages))["content"], "A")
        req = configured._request.await_args_list[2].kwargs["json"]
        self.assertFalse(req["stream"])
        self.assertNotIn("tools", req)
        self.assertEqual(req["model"], model)
        configured._request = AsyncMock(side_effect=[manifest, resident, result, {"models": []}])
        with self.assertRaises(ServiceError) as failure:
            await configured.complete(self.messages)
        self.assertEqual(failure.exception.code, "chat_model_mismatch")
        configured._request = AsyncMock(side_effect=[manifest, resident, {**result, "eval_count": 1000}, manifest])
        with self.assertRaises(ServiceError) as failure:
            await configured.complete(self.messages)
        self.assertEqual(failure.exception.code, "chat_unavailable")
        configured._request = AsyncMock(side_effect=[manifest, {"models": []}])
        with self.assertRaises(ServiceError) as failure:
            await configured.complete(self.messages)
        self.assertEqual(failure.exception.code, "chat_not_ready")
        configured._request = AsyncMock(side_effect=[manifest, result, resident])
        await configured.warmup()
        request = configured._request.await_args_list[1].kwargs["json"]
        self.assertEqual(request["messages"], [])
        self.assertEqual(request["options"]["num_ctx"], CONTEXT_TOKENS)


class DurableSchemas(TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "journal.sqlite3"
        self.schema = ToolSchema({"type": "integer"})
        self.grid = [self.schema.measure(i, context={}) for i in range(4)]

    def journal(self, *, create=True):
        model = FakeReader()
        cases = {name: (self.schema, SchemaRTM(model, self.schema.digest, self.grid, scope=name))
                 for name in ("one", "two")}
        return SchemaJournal(Ledger(self.path), cases, create=create)

    def event(self, identity, revision, kind="observe", **fields):
        return {"event_id": identity, "expected_revision": revision, "schema_sha256": self.schema.digest,
                "type": kind, "source": "unit", **fields}

    def test_axis_comparison_binds_the_separate_weight_file_to_its_scope(self):
        weights = self.path.with_suffix(".safetensors")
        save_file(RelationMemory().state_dict(), weights)
        digest = sha256(weights.read_bytes()).hexdigest()
        scope = {"schema": {"type": "object"}, "compound": False, "bind_policy_version": True,
                 "points": [{"payload": {"kind": 0, "bad": 1, "level": 0}, "context": {}}],
                 "instrumentation": {"purpose": "validate", "channels": {"limit": "limit", "aux": "auxiliary"}},
                 "require_execution_receipts": True, "learned_memory_comparison": True,
                 "hypothesis_prior": {"one-context": .25, "conjunction": .5, "exclusive": .25},
                 "relation_projection": {"capability": ["value", "request", "kind"],
                                         "input": ["value", "request", "bad"],
                                         "contexts": [["instrument", "limit"], ["value", "request", "level"]]}}
        enabled = {**scope, "name": "axis", "learned_axis_memory_sha256": digest}
        manifest = self.path.with_suffix(".json")
        manifest.write_text(json.dumps({"scopes": [enabled, {**scope, "name": "legacy"}]}))
        with patch("rtm_model.schema_manifest.PersistentRTM.load", return_value=FakeReader()):
            with self.assertRaisesRegex(ServiceError, "Axis memory weights are required"):
                load_cases(manifest, None, None)
            cases = load_cases(manifest, None, None, axis_memory_weights=weights)
            journal = SchemaJournal(Ledger(self.path), cases)
            self.assertEqual(journal.ledger.initial("axis")["learned_axis_memory_sha256"], digest)
            self.assertNotIn("learned_axis_memory_sha256", journal.ledger.initial("legacy"))
            self.assertEqual(SchemaJournal(Ledger(self.path), cases, create=False).audit(), {"axis": 0, "legacy": 0})
            with self.assertRaisesRegex(ValueError, "model weights must match"):
                cases["axis"][1].restore({**journal.ledger.initial("axis"), "learned_axis_memory_sha256": "0" * 64})
            manifest.write_text(json.dumps({"scopes": [{**enabled, "learned_axis_memory_sha256": "0" * 64}]}))
            with self.assertRaisesRegex(ServiceError, "matching weights digest"):
                load_cases(manifest, None, None, axis_memory_weights=weights)

    def test_mixed_scope_controls_are_persisted_independently_of_manifest_order(self):
        point = {"payload": 0, "context": {}}
        scope = {"schema": {"type": "integer"}, "compound": False, "points": [point], "bind_policy_version": True,
                 "instrumentation": {"purpose": "read limit", "channels": {"a": "limit", "b": "display"}}}
        guarded = {**scope, "name": "guarded", "require_versioned_measurements": True,
                   "require_execution_receipts": True, "require_correction_receipts": True}
        legacy = {**scope, "name": "legacy"}
        manifest = self.path.with_suffix(".json")
        with patch("rtm_model.schema_manifest.PersistentRTM.load", return_value=FakeReader()):
            for scopes in ((guarded, legacy), (legacy, guarded)):
                manifest.write_text(json.dumps({"scopes": scopes}))
                cases = load_cases(manifest, None, None)
                journal = SchemaJournal(Ledger(self.path), cases)
                self.assertEqual(journal.templates["guarded"].execution_request_identity(0), request_identity(0, {}))
                self.assertTrue(journal.ledger.initial("guarded")["require_versioned_measurements"])
                self.assertTrue(journal.ledger.initial("guarded")["require_correction_receipts"])
                self.assertNotIn("require_versioned_measurements", journal.ledger.initial("legacy"))
                self.assertNotIn("require_correction_receipts", journal.ledger.initial("legacy"))
                self.assertNotIn("execution_grid_sha256", journal.ledger.initial("legacy"))
                self.assertEqual(journal.audit(), {"guarded": 0, "legacy": 0})
            manifest.write_text(json.dumps({"scopes": [{**guarded, "points": [point, point]}]}))
            with self.assertRaisesRegex(ValueError, "distinct raw identities"):
                load_cases(manifest, None, None)
            manifest.write_text(json.dumps({"scopes": [{**legacy, "require_correction_receipts": True}]}))
            with self.assertRaisesRegex(ServiceError, "Correction receipts require execution receipts"):
                load_cases(manifest, None, None)

    def test_approved_execution_receipt_cannot_move_to_another_point_or_event(self):
        cases = {"one": (self.schema, SchemaRTM(FakeReader(), self.schema.digest, self.grid, scope="one",
                 bind_policy_version=True, require_execution_receipts=True,
                 request_identities=[request_identity(point, {}) for point in range(len(self.grid))]))}
        journal = SchemaJournal(Ledger(self.path), cases)
        journal.append("one", self.event("epoch", 0, "policy_epoch", policy_version="first"))
        attempt = "a"*64
        receipt = {"scope": "one", "attempt": attempt, "status": "completed", "outcome": 0,
                   "policy_version": "first", "request_sha256": request_identity(0, {})}
        entry = self.event(attempt, 1, point=0, rejected=0, policy_version="first", receipt=receipt)
        for changes in ({"point": 1}, {"event_id": "another"}, {"receipt": {**receipt, "policy_version": "older"}}):
            with self.assertRaises(ServiceError) as raised:
                journal.append("one", {**entry, **changes})
            self.assertEqual(raised.exception.code, "execution_receipt_conflict")
        self.assertEqual(journal.append("one", entry), (2, True))
        self.assertEqual(journal.append("one", entry), (2, False))
        self.assertEqual(journal.audit(), {"one": 2})

    def test_failure_type_correction_is_scoped_to_a_fresh_execution_and_replays(self):
        schema = self.schema
        cases = {"one": (schema, SchemaRTM(FakeReader(), schema.digest, self.grid, scope="one",
                 bind_policy_version=True, require_execution_receipts=True, failure_codes=["syntax", "limit"],
                 request_identities=[request_identity(point, {}) for point in range(len(self.grid))]))}
        journal = SchemaJournal(Ledger(self.path), cases)
        journal.append("one", self.event("epoch", 0, "policy_epoch", policy_version="first"))
        execution = "a" * 64
        receipt = {"scope": "one", "attempt": execution, "status": "completed", "outcome": 1, "failure_code": "syntax",
                   "policy_version": "first", "request_sha256": request_identity(0, {})}
        observed = self.event(execution, 1, point=0, rejected=1, policy_version="first", receipt=receipt)
        journal.append("one", observed)
        self.assertEqual(journal.execution_outcome("one", 0, "first"),
                         {"status": "observed", "revision": 2, "outcome": 1, "failure_code": "syntax"})
        corrected = "b" * 64
        correction = self.event(corrected, 2, "correct", target=execution, rejected=1, policy_version="first")
        moved = {**receipt, "attempt": corrected, "request_sha256": request_identity(1, {})}
        for supplied, code in (({}, "execution_receipt_required"), ({"receipt": receipt}, "execution_receipt_conflict"),
                               ({"receipt": moved}, "execution_receipt_conflict"),
                               ({"receipt": {**receipt, "attempt": corrected, "failure_code": "other"}},
                                "execution_failure_code_conflict")):
            with self.assertRaises(ServiceError) as raised:
                journal.append("one", {**correction, **supplied})
            self.assertEqual(raised.exception.code, code)
        correction["receipt"] = {**receipt, "attempt": corrected, "failure_code": "limit"}
        self.assertEqual(journal.append("one", correction), (3, True))
        reopened = SchemaJournal(Ledger(self.path), cases, create=False)
        self.assertEqual(reopened.append("one", correction), (3, False))
        self.assertEqual(reopened.execution_outcome("one", 0, "first"),
                         {"status": "observed", "revision": 3, "outcome": 1, "failure_code": "limit"})
        reopened.append("one", self.event("retraction", 3, "retract", target=execution, policy_version="first"))
        self.assertEqual(reopened.execution_outcome("one", 0, "first"), {"status": "abstained", "revision": 4})
        self.assertEqual(reopened.audit(), {"one": 4})

    def test_opted_in_binary_correction_requires_a_new_receipt_for_the_target(self):
        cases = {"one": (self.schema, SchemaRTM(FakeReader(), self.schema.digest, self.grid, scope="one",
                 bind_policy_version=True, require_execution_receipts=True, require_correction_receipts=True,
                 request_identities=[request_identity(point, {}) for point in range(len(self.grid))]))}
        journal = SchemaJournal(Ledger(self.path), cases)
        version = {"policy_version": "first"}
        journal.append("one", self.event("epoch", 0, "policy_epoch", **version))
        target, attempt = "a" * 64, "b" * 64
        original = {"scope": "one", "attempt": target, "status": "completed", "outcome": 0,
                    "request_sha256": request_identity(0, {}), **version}
        journal.append("one", self.event(target, 1, point=0, rejected=0, receipt=original, **version))
        receipt = {**original, "attempt": attempt, "outcome": 1}
        correction = self.event(attempt, 2, "correct", target=target, rejected=1, **version)
        before = journal.ledger.get("one")
        for invalid, error in (({}, "execution_receipt_required"),
                               ({"receipt": original}, "execution_receipt_conflict"),
                               ({"receipt": {**receipt, "request_sha256": request_identity(1, {})}}, "execution_receipt_conflict"),
                               ({"receipt": receipt, "target": "unknown"}, "execution_receipt_conflict")):
            with self.assertRaises(ServiceError) as raised:
                journal.append("one", {**correction, **invalid})
            self.assertEqual(raised.exception.code, error)
            self.assertEqual(journal.ledger.get("one"), before)
        self.assertEqual(journal.append("one", {**correction, "receipt": receipt}), (3, True))
        reopened = SchemaJournal(Ledger(self.path), cases, create=False)
        self.assertEqual(reopened.append("one", {**correction, "receipt": receipt}), (3, False))
        self.assertEqual(reopened.model_at("one")[1].agreed_outcome(0), 1)
        self.assertEqual(reopened.audit(), {"one": 3})

    def test_failure_types_survive_pending_temporal_evidence_and_its_correction(self):
        cases = {"one": (self.schema, SchemaRTM(FakeReader(), self.schema.digest, self.grid, scope="one",
                 bind_policy_version=True, require_execution_receipts=True, failure_codes=["syntax", "limit"],
                 temporal_probes=(0, 1, 2, 3),
                 request_identities=[request_identity(point, {}) for point in range(len(self.grid))]))}
        journal = SchemaJournal(Ledger(self.path), cases)
        journal.append("one", self.event("epoch", 0, "policy_epoch", policy_version="first"))

        def record(identity, revision, kind, code=None, **fields):
            receipt = {"scope": "one", "attempt": identity, "status": "completed", "outcome": int(code is not None),
                       "policy_version": "first", "request_sha256": request_identity(0, {})}
            if code is not None:
                receipt["failure_code"] = code
            return self.event(identity, revision, kind, rejected=receipt["outcome"], policy_version="first",
                              receipt=receipt, **fields)

        journal.append("one", record("a" * 64, 1, "observe", point=0))
        journal.append("one", record("b" * 64, 2, "observe", "syntax", point=0))
        plan = journal.temporal_plan("one")["plan"]
        self.assertEqual(plan["kind"], "recheck")
        journal.append("one", record("c" * 64, 3, "temporal_result", "limit", point=0, plan_sha256=plan["plan_sha256"]))
        self.assertEqual(journal.execution_outcome("one", 0, "first"), {"status": "abstained", "revision": 4})
        journal.append("one", record("d" * 64, 4, "correct", "limit", target="b" * 64))
        _, state = journal.ledger.get("one")
        self.assertEqual([row["failure_code"] for _, row in state["temporal"]["records"]], ["limit", "limit"])
        self.assertEqual(SchemaJournal(Ledger(self.path), cases, create=False).audit(), {"one": 5})

    def test_type_only_transition_and_its_proof_are_receipt_bound(self):
        grid = [self.schema.measure(point, context={}) for point in range(8)]
        memory = SchemaRTM(FakeReader(), self.schema.digest, grid, scope="one", bind_policy_version=True,
                           require_execution_receipts=True, failure_codes=["syntax", "limit"], temporal_probes=(3, 4),
                           request_identities=[request_identity(point, {}) for point in range(len(grid))],
                           track_failure_transitions=True)
        cases = {"one": (self.schema, memory)}
        journal = SchemaJournal(Ledger(self.path), cases)
        journal.append("one", self.event("epoch", 0, "policy_epoch", policy_version="first"))

        def record(journal, point, failure=None, kind="observe", **fields):
            revision = journal.ledger.get("one")[0]
            identity = f"{revision:064x}"
            if kind != "correct":
                fields["point"] = point
            receipt = {"scope": "one", "attempt": identity, "status": "completed", "outcome": int(failure is not None),
                       "policy_version": "first", "request_sha256": request_identity(point, {})}
            if failure is not None:
                receipt["failure_code"] = failure
            journal.append("one", self.event(identity, revision, kind, rejected=receipt["outcome"],
                                             policy_version="first", receipt=receipt, **fields))
            return identity

        record(journal, 0)
        for point in (3, 4, 7):
            record(journal, point, "syntax")
        for point in (3, 4):
            record(journal, point, "limit")
            plan = journal.temporal_plan("one")["plan"]
            self.assertEqual((plan["kind"], plan["point"]), ("recheck", point))
            self.assertEqual(journal.execution_outcome("one", 7, "first")["status"], "abstained")
            record(journal, point, "limit", "temporal_result", plan_sha256=plan["plan_sha256"])
        for point in (0, 1, 2, 5, 6):
            record(journal, point, "limit" if point >= 3 else None)
        journal = SchemaJournal(Ledger(self.path), cases, create=False)
        late = []
        for point in (3, 4):
            plan = journal.temporal_plan("one")["plan"]
            self.assertEqual((plan["kind"], plan["point"]), ("confirm", point))
            late.append(record(journal, point, "limit", "temporal_result", plan_sha256=plan["plan_sha256"]))
        final = journal.temporal_plan("one")
        self.assertEqual((final["epoch"], final["phase"], final["plan"]), (2, "active", None))
        with patch.object(SchemaRTM, "snapshot", side_effect=AssertionError("Proof lookup must not serialize the snapshot.")):
            self.assertEqual(journal.execution_outcome("one", 3, "first")["failure_code"], "limit")
        self.assertEqual(journal.execution_outcome("one", 7, "first")["status"], "abstained")
        record(journal, 3, "syntax", "correct", target=late[0])
        self.assertEqual(journal.temporal_plan("one")["phase"], "invalidated")
        self.assertEqual(journal.execution_outcome("one", 3, "first")["status"], "abstained")
        record(journal, 3, "limit", "correct", target=late[0])
        self.assertEqual(journal.execution_outcome("one", 3, "first")["failure_code"], "limit")
        self.assertEqual(journal.audit(), {"one": final["revision"] + 2})
        legacy = {"one": (self.schema, SchemaRTM(FakeReader(), self.schema.digest, grid, scope="one",
                  bind_policy_version=True, require_execution_receipts=True, failure_codes=["syntax", "limit"],
                  temporal_probes=(3, 4), request_identities=[request_identity(point, {}) for point in range(len(grid))]))}
        with self.assertRaisesRegex(ValueError, "initial binding"):
            SchemaJournal(Ledger(self.path), legacy, create=False)

    def test_cross_instance_reads_observe_commits_and_replay_after_restart(self):
        left, right = self.journal(), self.journal()
        first = self.event("observed", 0, point=0, rejected=0)
        self.assertEqual(right.forecast("one", self.grid[0]), (0, None))
        self.assertEqual(left.append("one", first), (1, True))
        self.assertEqual(right.forecast("one", self.grid[0]), (1, 0.1))
        self.assertEqual(right.forecast("two", self.grid[0]), (0, None))
        self.assertEqual(right.append("one", first), (1, False))
        with self.assertRaises(ServiceError) as raised:
            right.append("one", {**first, "rejected": 1})
        self.assertEqual(raised.exception.code, "event_conflict")

        correction = self.event("correction", 1, "correct", target="observed", rejected=1)
        self.assertEqual(right.append("one", correction), (2, True))
        restarted = self.journal(create=False)
        self.assertEqual(restarted.forecast("one", self.grid[0]), (2, 0.9))
        self.assertEqual(restarted.audit(), {"one": 2, "two": 0})

    def test_warm_revision_read_uses_one_committed_snapshot_during_correction(self):
        writer, reader = self.journal(), self.journal()
        writer.append("one", self.event("observed", 0, point=0, rejected=0))
        self.assertEqual(reader.forecast("one", self.grid[0]), (1, 0.1))
        self.assertEqual(reader.ledger.get("one", known_revision=1), (1, None))
        self.assertIsNotNone(reader.ledger.get("two", known_revision=1)[1])
        original = reader.ledger.get

        def committing_read(name, *, known_revision=None):
            matched = original(name, known_revision=known_revision)
            self.assertEqual(matched, (1, None))
            writer.append("one", self.event("corrected", 1, "correct", target="observed", rejected=1))
            return matched

        with patch.object(reader.ledger, "get", side_effect=committing_read):
            self.assertEqual(reader.forecast("one", self.grid[0]), (1, 0.1))
        self.assertEqual(reader.forecast("one", self.grid[0]), (2, 0.9))
        self.assertEqual(reader.forecast("two", self.grid[0]), (0, None))

    def test_local_reads_reuse_only_successfully_committed_views(self):
        from rtm_service.ledger import canonical

        journal = self.journal()
        first = self.event("first", 0, point=0, rejected=0)
        self.assertEqual(journal.append("one", first), (1, True))
        with patch.object(SchemaRTM, "replay", side_effect=AssertionError("Committed view was rebuilt")):
            self.assertEqual(journal.forecast("one", self.grid[0]), (1, 0.1))
            older_view = journal._view("one")
            _, committed, _, _ = older_view

        def fail_materialization(value):
            if "evidence" in value:
                raise RuntimeError("materialization interrupted")
            return canonical(value)

        correction = self.event("correction", 1, "correct", target="first", rejected=1)
        with patch("rtm_service.ledger.canonical", side_effect=fail_materialization):
            with self.assertRaisesRegex(RuntimeError, "materialization interrupted"):
                journal.append("one", correction)
        revision, observed = journal.model_at("one")
        self.assertEqual(revision, 1)
        self.assertIs(observed, committed)
        self.assertEqual(journal.append("one", correction), (2, True))
        journal._remember_view("one", older_view)
        with patch.object(SchemaRTM, "replay", side_effect=AssertionError("A delayed writer replaced the latest view")):
            self.assertEqual(journal.forecast("one", self.grid[0]), (2, 0.9))
        self.assertEqual(journal.audit(), {"one": 2, "two": 0})

    def test_paired_forecasts_keep_snapshot_if_writer_commits_between_models(self):
        writer, reader = self.journal(), self.journal()
        writer.append("one", self.event("observed", 0, point=0, rejected=0))
        original = SchemaRTM.forecast_measurement

        def structural(memory, point, instruments):
            result = original(memory, point, instruments)
            writer.append("one", self.event("corrected", 1, "correct", target="observed", rejected=1))
            return result

        def candidate(memory, point, instruments, identity, sources):
            self.assertEqual(sources(("observed",)), {"observed": "unit"})
            _, probability = original(memory, point, instruments)
            return {"status": "certified", "probability": probability}

        with (patch.object(SchemaRTM, "forecast_measurement", structural),
              patch.object(SchemaRTM, "hypothesis_forecast", candidate),
              patch.object(reader.ledger, "receipt_sources", wraps=reader.ledger.receipt_sources) as provenance):
            result = reader.paired_forecast("one", self.grid[0], {}, "raw")
            provenance.assert_called_once_with("one", 1, ("observed",))
        self.assertEqual(result, (1, {"status": "certified", "probability": 0.1}, 0.1))
        self.assertEqual(reader.forecast("one", self.grid[0]), (2, 0.9))
        with patch.object(SchemaRTM, "hypothesis_forecast") as unused_candidate:
            fallback = reader.paired_forecast("one", self.grid[0], {}, "raw", fallback_only=True)
            unused_candidate.assert_not_called()
        self.assertEqual(fallback, (2, {"status": "structural", "probability": 0.9}, 0.9))

    def test_plan_binds_scope_and_database_revision(self):
        journal = self.journal()
        first = self.event("initial", 0, point=0, rejected=0)
        for name in ("one", "two"):
            journal.append(name, first)
        probe = journal.plan("one")["plan"]
        self.assertIsNotNone(probe)
        receipt = self.event("intervention", 1, "probe", point=probe["point"], rejected=1,
                             plan_sha256=probe["plan_sha256"])
        with self.assertRaises(ServiceError) as raised:
            journal.append("two", receipt)
        self.assertEqual(raised.exception.code, "stale_probe")
        self.assertEqual(journal.append("one", receipt), (2, True))
        repeated = {**receipt, "event_id": "other-intervention"}
        with self.assertRaises(ServiceError) as raised:
            journal.append("one", repeated)
        self.assertEqual(raised.exception.code, "stale_revision")

    def test_temporal_confirmation_is_revision_bound_and_survives_restart(self):
        points = [self.schema.measure(i, context={}) for i in range(16)]
        cases = {name: (self.schema, SchemaRTM(FakeReader(), self.schema.digest, points, scope=name,
                                             temporal_probes=[10, 11, 12]))
                 for name in ("one", "two")}
        journal = SchemaJournal(Ledger(self.path), cases)
        for name in cases:
            for i, (point, truth) in enumerate(((0, 0), (7, 0), (8, 1), (15, 1), (6, 1))):
                journal.append(name, self.event(f"seed-{i}", i, point=point, rejected=truth))
        self.assertEqual(journal.forecast("one", points[0]), (5, None))
        plan = journal.temporal_plan("one")["plan"]
        receipt = self.event("rechecked", 5, "temporal_result", point=6, rejected=1,
                             plan_sha256=plan["plan_sha256"])
        with self.assertRaises(ServiceError) as foreign:
            journal.append("two", receipt)
        self.assertEqual(foreign.exception.code, "stale_temporal_plan")
        journal.append("one", receipt)
        journal.append("one", self.event("another", 6, point=5, rejected=1))
        pending = journal.temporal_plan("one")
        restarted = SchemaJournal(Ledger(self.path), cases, create=False)
        self.assertEqual(restarted.temporal_plan("one"), pending)
        self.assertEqual(restarted.append("one", receipt), (6, False))
        self.assertEqual(restarted.audit(), {"one": 7, "two": 5})
        restarted.append("one", self.event("withdraw", 7, "retract", target="another"))
        self.assertEqual(restarted.temporal_plan("one")["phase"], "unresolved")
        self.assertEqual(restarted.forecast("one", points[0]), (8, None))
        restarted.append("one", self.event("reset", 8, "temporal_reset"))
        self.assertEqual(restarted.temporal_plan("one"), {"revision": 9, "epoch": 1, "phase": "active", "plan": None})
        self.assertEqual(restarted.forecast("one", points[0]), (9, None))
        self.assertEqual(restarted.audit(), {"one": 9, "two": 5})

    def test_storage_does_not_use_wal_on_unfixed_sqlite(self):
        ledger = self.journal().ledger
        self.assertEqual(safe_journal_mode((3, 50, 4)), "DELETE")
        self.assertEqual(safe_journal_mode((3, 50, 7)), "WAL")
        self.assertEqual(safe_journal_mode((3, 51, 3)), "WAL")
        with ledger.connect() as connection:
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0].upper(),
                             safe_journal_mode(sqlite3.sqlite_version_info))
            self.assertEqual(connection.execute("PRAGMA synchronous").fetchone(), (3,))

    def test_scope_registration_rolls_back_if_one_manifest_conflicts(self):
        journal = self.journal()
        reader = FakeReader()
        cases = {"new": (self.schema, SchemaRTM(reader, self.schema.digest, self.grid, scope="new")),
                 "one": (self.schema, SchemaRTM(reader, self.schema.digest, self.grid[1:], scope="one"))}
        with self.assertRaises(ServiceError) as raised:
            SchemaJournal(journal.ledger, cases)
        self.assertEqual(raised.exception.code, "schema_conflict")
        with self.assertRaises(ServiceError) as absent:
            journal.ledger.initial("new")
        self.assertEqual(absent.exception.code, "unknown_memory")

    def test_calibration_reuses_only_intact_values_for_an_exact_model_binding(self):
        ledger = Ledger(self.path)
        first = CalibrationReader("model-a")
        self.assertEqual(first.prepare_schema_outcomes(ledger), "computed")
        self.assertEqual(first.calls, 1)
        restart = CalibrationReader("model-a")
        self.assertEqual(restart.prepare_schema_outcomes(Ledger(self.path)), "restored")
        self.assertEqual(restart._schema_scores, (0.1, 0.9))
        self.assertEqual(restart.calls, 0)
        changed = CalibrationReader("model-b")
        self.assertEqual(changed.prepare_schema_outcomes(ledger), "computed")
        self.assertEqual(changed.calls, 1)
        with ledger.connect(write=True) as db:
            db.execute("UPDATE schema_calibrations SET payload='[0.2,0.8]'")
        self.assertEqual(CalibrationReader("model-a").prepare_schema_outcomes(ledger), "computed")
        with ledger.connect() as db:
            keys = db.execute("SELECT cache_key FROM schema_calibrations").fetchall()
        for (key,) in keys:
            ledger.save_calibration(key, [0.8, 0.2])
        self.assertEqual(CalibrationReader("model-a").prepare_schema_outcomes(ledger), "computed")

    def test_live_measurement_ticket_and_evidence_survive_only_as_intended(self):
        ledger = Ledger(self.path)
        grid = [self.grid[2], self.grid[2], self.grid[0], self.grid[0]]
        catalog = {"purpose": "Choose a limit", "channels": {"a": "unrelated", "b": "limit"}}
        reader = FakeReader()
        cases = {name: (self.schema, SchemaRTM(reader, self.schema.digest, grid, scope=name, instrumentation=catalog))
                 for name in ("one", "two")}
        journal = SchemaJournal(ledger, cases)
        self.assertIsNone(journal.measurement_plan("one")["plan"])
        for name in cases:
            journal.append(name, self.event("a", 0, point=0, rejected=1))
            journal.append(name, self.event("b", 1, point=1, rejected=0))
        self.assertEqual(journal.forecast("one", grid[0]), (2, None))
        plan = journal.measurement_plan("one")["plan"]
        self.assertEqual(plan["instrument"], "b")
        receipt = self.event("reading", 2, "measure", instrument="b", values=[1, 3, 1, 3],
                             plan_sha256=plan["plan_sha256"])
        with self.assertRaises(ServiceError) as foreign:
            journal.append("two", receipt)
        self.assertEqual(foreign.exception.code, "stale_measurement")
        restart = SchemaJournal(ledger, cases)
        with self.assertRaises(ServiceError) as stale_process:
            restart.append("one", receipt)
        self.assertEqual(stale_process.exception.code, "stale_measurement")
        self.assertEqual(journal.append("one", receipt), (3, True))
        self.assertEqual(restart.append("one", receipt), (3, False))
        self.assertEqual(restart.forecast("one", grid[0], {"b": 1}), (3, 0.9))
        self.assertEqual(restart.forecast("one", grid[0], {"b": 3}), (3, 0.1))
        self.assertEqual(restart.forecast("one", grid[0], {"b": 5}), (3, None))
        self.assertEqual(restart.forecast("one", grid[0]), (3, None))
        self.assertEqual(restart.audit(), {"one": 3, "two": 2})
        self.assertEqual(restart.append("one", self.event("withdraw", 3, "unmeasure", instrument="b")), (4, True))
        self.assertEqual(restart.forecast("one", grid[0]), (4, None))
        self.assertEqual(restart.audit(), {"one": 4, "two": 2})

    def test_cached_instrument_ranking_binds_model_purpose_and_ordered_descriptions(self):
        ledger = Ledger(self.path)
        descriptions = ("exterior color", "allowed size")
        reader = CalibrationReader("fixture")
        self.assertEqual(reader.prepare_instrument_ranking(ledger, "purpose", descriptions), [1, 0])
        self.assertEqual(reader.calls, 1)
        reopened = CalibrationReader("fixture")
        self.assertEqual(reopened.prepare_instrument_ranking(Ledger(self.path), "purpose", descriptions), [1, 0])
        self.assertEqual(reopened.calls, 0)
        reopened.prepare_instrument_ranking(ledger, "new purpose", descriptions)
        reopened.prepare_instrument_ranking(ledger, "purpose", descriptions[::-1])
        self.assertEqual(reopened.calls, 2)
        changed = CalibrationReader("new model")
        changed.prepare_instrument_ranking(ledger, "purpose", descriptions)
        self.assertEqual(changed.calls, 1)
        with ledger.connect(write=True) as db:
            db.execute("UPDATE schema_calibrations SET digest='malformed'")
        reopened.prepare_instrument_ranking(ledger, "purpose", descriptions)
        self.assertEqual(reopened.calls, 3)
