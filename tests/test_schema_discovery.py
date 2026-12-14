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
