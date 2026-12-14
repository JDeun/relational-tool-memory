import json
import unittest

from jsonschema import ValidationError
from torch import nn

from rtm_model.discovery import Discovery, Evidence, measurements
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema


POINTS = [dict(measurements({"args": {"pieces": ["part"] * size}, "quota": limit}))
          for size in range(4) for limit in range(4)]


class Reader(nn.Module):
    scope = "scope-a"
    weights_digest = "test-reader"

    def decode_schema_outcomes(self):
        return 0.1, 0.9


class SchemaDiscoveryContract(unittest.TestCase):
    def test_forecast_rejects_ambiguous_evidence_and_preserves_recovery(self):
        memory = SchemaRTM(Reader(), "digest-a", POINTS)
        self.assertEqual(memory.forecast([0, -1]), (0, [None, None]))
        memory.observe("success", 0, 0)
        changed = memory.snapshot()
        memory.observe("conflict", 0, 1)
        self.assertEqual(memory.forecast([0])[1], [None])
        memory.retract("conflict")
        self.assertEqual(memory.forecast_measurement(POINTS[0]), (3, 0.1))
        memory.restore(json.loads(json.dumps(changed)))
        self.assertEqual(memory.forecast_measurement(POINTS[0]), (1, 0.1))
        with self.assertRaises(ValueError):
            memory.restore({**changed, "schema_sha256": "digest-b"})
        with self.assertRaises(ValueError):
            memory.restore({**changed, "compound": True})
        self.assertEqual(memory.snapshot(), changed)

    def test_interventions_cannot_move_between_scopes(self):
        left, right = Discovery(POINTS), Discovery(POINTS)
        for study in (left, right):
            study.observe("baseline", Evidence(0, 0))
        proposed = left.plan()
        with self.assertRaises(ValueError):
            right.record("probe", proposed, 1)
        left.record("probe", proposed, 1)
        with self.assertRaises(ValueError):
            left.record("probe", proposed, 1)

    def test_schema_uses_local_references_and_never_requests_a_remote_one(self):
        schema = ToolSchema({"$ref": "#/$defs/value", "$defs": {"value": {"type": "integer", "minimum": 1}}})
        self.assertEqual(schema.measure(2, context={}), {("value", "request"): 2})
        with self.assertRaises(ValidationError):
            schema.measure(0, context={})
        with self.assertRaises(ValueError):
            ToolSchema({"$ref": "https://invalid.example/unsupported.json"})
        literal = ToolSchema({"type": "object", "properties": {"$ref": {"type": "string"}}})
        self.assertEqual(literal.measure({"$ref": "abc"}, context={}), {("length", "request", "$ref"): 3})

    def test_declared_categories_distinguish_equal_length_values_without_ordering_them(self):
        schema = {"$defs": {"mode": {"enum": ["scan", "send", "slow"]}},
                  "properties": {"settings": {"properties": {"mode": {"$ref": "#/$defs/mode"}}}}}
        original, candidate = ToolSchema(schema), ToolSchema(schema, categorical=True)
        arguments = [{"settings": {"mode": mode}} for mode in ("scan", "send", "slow")]
        plain = [original.measure(row, context={}) for row in arguments]
        richer = [candidate.measure(row, context={}) for row in arguments]
        self.assertTrue(all(point == plain[0] for point in plain))
        memory = Discovery(richer)
        memory.observe("initial", Evidence(0, 0))
        for expected in (1, 2):
            check = memory.plan()
            self.assertEqual((check.anchor, check.point), (0, expected))
            memory.record(f"probe-{expected}", check, int(expected == 1))
        self.assertTrue(memory.explanation())
        self.assertTrue(all(condition.operator == "=" for condition in memory.explanation()))

    def test_category_and_length_are_one_physical_intervention(self):
        schema = ToolSchema({"properties": {"mode": {"enum": ["on", "sleep"]}, "size": {"type": "integer"}}},
                            categorical=True)
        arguments = [{"mode": mode, "size": size} for mode, size in (("on", 1), ("sleep", 1), ("sleep", 2))]
        memory = Discovery([schema.measure(row, context={}) for row in arguments])
        memory.observe("initial", Evidence(0, 0))
        check = memory.plan()
        self.assertEqual((check.anchor, check.point), (0, 1))

    def test_probe_policy_is_part_of_the_snapshot_identity(self):
        ordinary = SchemaRTM(Reader(), "digest-a", POINTS)
        coverage = SchemaRTM(Reader(), "digest-a", POINTS, prefer_coverage=True)
        for memory in (ordinary, coverage):
            memory.observe("initial", 0, 0)
        self.assertNotIn("probe_policy", ordinary.snapshot())
        self.assertEqual(coverage.snapshot()["probe_policy"], "coverage")
        with self.assertRaises(ValueError):
            ordinary.restore(coverage.snapshot())
        self.assertEqual(coverage.replay(coverage.snapshot()).snapshot(), coverage.snapshot())
