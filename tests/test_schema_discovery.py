import json
import unittest
from decimal import Decimal

from jsonschema import ValidationError
from torch import nn

from rtm_model.discovery import Discovery, Evidence, compare, measurements
from rtm_model.request_condition import (
    Candidate,
    RequestConditionGrid,
    distinguishing_point,
)
from rtm_model.schema_memory import SchemaRTM
from rtm_model.schema_relation import RelationProjection
from rtm_model.tool_schema import PRESENCE_DOMAIN, ToolSchema

POINTS = [dict(measurements({"args": {"pieces": ["part"] * size}, "quota": limit}))
          for size in range(4) for limit in range(4)]


class Reader(nn.Module):
    scope = "scope-a"
    weights_digest = "test-reader"

    def decode_schema_outcomes(self):
        return 0.1, 0.9


class SchemaDiscoveryContract(unittest.TestCase):
    def test_grid_reuse_keeps_measurements_evidence_and_intervention_epochs_separate(self):
        memory = SchemaRTM(Reader(), "measure", [{("value", "request", "size"): i} for i in range(4)],
                           instrumentation={"purpose": "check", "channels": {"limit": "limit", "style": "style"}})
        evidence = [["accepted", {"point": 0, "rejected": 0, "kind": "observation"}],
                    ["rejected", {"point": 3, "rejected": 1, "kind": "observation"}]]
        active = memory.fresh_projection(evidence, measurements={"limit": [1, 1, 1, 1]})
        replay = memory.replay(active.snapshot())
        different = memory.fresh_projection(evidence, measurements={"limit": [2, 2, 2, 2]})
        self.assertIs(active._discovery._rows, replay._discovery._rows)
        self.assertNotEqual(active._discovery._rows, different._discovery._rows)
        old_plan = active.plan()
        self.assertIsNotNone(old_plan)
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            replay.record("stale", old_plan, 0)
        replay.record("probe", replay.plan(), 0)
        self.assertEqual(len(active.snapshot()["evidence"]), 2)
        self.assertEqual(len(replay.snapshot()["evidence"]), 3)

    def test_bounded_forecast_replays_and_requires_an_approved_intervention(self):
        omitted = ((3, 1), (1, 3))
        grid = [{"size": size, "quota": quota} for size in range(4) for quota in range(4)
                if (size, quota) not in omitted]
        memory = SchemaRTM(Reader(), "bounded", grid, bounded_forecast=True)
        unconfigured = SchemaRTM(Reader(), "bounded", grid)

        def label(index):
            return int(grid[index]["size"] > grid[index]["quota"])

        for i, point in enumerate(grid):
            if point["quota"] == 2 and point["size"] != 2:
                memory.observe(f"observed-{i}", i, label(i))
        new = {"size": 3, "quota": 1}
        self.assertIsNone(memory.forecast_measurement(new)[1])
        while check := memory.plan():
            memory.record(f"probe-{check.point}", check, label(check.point))
        prediction = memory.forecast_measurement(new)
        self.assertEqual(prediction[1], 0.9)
        self.assertEqual(memory.forecast_measurement({"size": 1, "quota": 3})[1], 0.1)
        self.assertIsNone(memory.forecast_measurement({"size": 4, "quota": 1})[1])
        self.assertIsNone(memory.forecast_measurement({**new, "unexpected": 0})[1])
        self.assertIsNone(unconfigured.forecast_measurement(new)[1])
        self.assertEqual(memory.replay(memory.snapshot()).forecast_measurement(new), prediction)
        with self.assertRaises(ValueError):
            unconfigured.restore(memory.snapshot())
        previous = memory.snapshot()["evidence"][0][1]
        memory.observe("contradiction", previous["point"], 1-previous["rejected"])
        self.assertIsNone(memory.forecast_measurement(new)[1])
        memory.retract("contradiction")
        self.assertEqual(memory.forecast_measurement(new)[1], prediction[1])

    def test_bounded_forecast_retains_aliases_that_diverge_beyond_grid(self):
        grid = [{"size": size, "quota": quota, "proxy": quota} for size in range(4) for quota in range(4)]
        study = Discovery(grid, bounded_forecast=True)
        for i, point in enumerate(grid):
            if point["quota"] == 2 and point["size"] != 2:
                study.observe(f"seed-{i}", Evidence(i, int(point["size"] > point["quota"])))
        check = study.plan()
        self.assertIsNotNone(check)
        study.record("boundary", check, int(grid[check.point]["size"] > grid[check.point]["quota"]))
        self.assertIsNone(study.forecast_new({"size": 2, "quota": 1, "proxy": 3}))

    def test_bounded_forecast_keeps_both_sides_of_an_unmeasured_integer_cut(self):
        values = (-10**12, -4, -2, 4, 10**12)
        study = Discovery([{"size": value} for value in values], bounded_forecast=True)
        for index in (0, 1, 2, 4):
            study.observe(f"seed-{index}", Evidence(index, int(values[index] > -2)))
        check = study.plan()
        self.assertEqual(check.point, 3)
        study.record("boundary", check, 1)
        self.assertEqual(study.forecast_new({"size": -3}), 0)
        self.assertIsNone(study.forecast_new({"size": -1}))
        self.assertIsNone(study.forecast_new({"size": 3}))
        self.assertEqual(study.forecast_new({"size": 5}), 1)

    def test_bounded_integer_cuts_match_exhaustive_small_domain(self):
        values = (-9, -3, 0, 2, 8)
        domain = range(values[0], values[-1]+1)
        cuts = [[point < level for point in domain] for level in domain]
        equalities = [[point == level for point in domain] for level in values]
        atoms = cuts + equalities
        candidates = atoms + [[not value for value in row] for row in atoms]
        for boundary in domain[1:]:
            study = Discovery([{"size": value} for value in values], bounded_forecast=True)
            actual = [int(value >= boundary) for value in values]
            for i, result in enumerate(actual):
                study.observe(f"evidence-{i}", Evidence(i, result, "intervention" if i == 2 else "observation"))
            consistent = [row for row in candidates if [row[value-domain.start] for value in values] == actual]
            for query in set(domain).difference(values):
                possible = {row[query-domain.start] for row in consistent}
                expected = int(possible.pop()) if len(possible) == 1 else None
                self.assertEqual(study.forecast_new({"size": query}), expected, (boundary, query))

    def test_bounded_compound_retains_an_atom_that_is_constant_on_approved_rows(self):
        grid = [{"x": a, "y": a, "z": z} for a in range(4) for z in range(4)]
        study = Discovery(grid, bounded_forecast=True, compound=True)
        for i, point in enumerate(grid):
            if point["x"] == 2 and point["z"] != 2:
                study.observe(f"seed-{i}", Evidence(i, int(point["z"] >= 2)))
        while check := study.plan():
            study.record(f"probe-{check.point}", check, int(grid[check.point]["z"] >= 2))
        self.assertTrue(any(event.kind == "intervention" for _, event in study.evidence))
        self.assertIsNone(study.forecast_new({"x": 1, "y": 3, "z": 0}))

    def test_probe_path_reaches_disagreement_without_certifying_the_intermediate_step(self):
        points = [{"size": size, "quota": quota} for size, quota in
                  ((1, 5), (2, 1), (2, 3), (3, 1), (4, 1), (4, 6), (5, 4), (6, 2))]
        memories = [SchemaRTM(Reader(), "paths", points, bounded_forecast=True, allow_probe_paths=enabled)
                    for enabled in (False, True)]
        for memory in memories:
            for index, outcome in ((1, 1), (2, 0), (6, 1)):
                memory.observe(f"seed-{index}", index, outcome)
        control, memory = memories
        self.assertIsNone(control.plan())
        self.assertIsNone(memory.plan(allowed={3, 5}))
        check = memory.plan()
        self.assertEqual((check.anchor, check.point, check.discriminating), (1, 4, False))
        memory.record("on-the-path", check, 1)
        query = {"size": 4, "quota": 5}
        self.assertIsNone(memory.forecast_measurement(query)[1])
        self.assertEqual(memory.snapshot()["evidence"][-1][1]["kind"], "observation")
        next_check = memory.plan()
        self.assertEqual((next_check.anchor, next_check.point, next_check.discriminating), (4, 5, True))
        memory.record("separated", next_check, 0)
        self.assertEqual(memory.forecast_measurement(query)[1], 0.1)
        self.assertEqual(memory.replay(memory.snapshot()).forecast_measurement(query)[1], 0.1)
        with self.assertRaisesRegex(ValueError, "must match"):
            control.restore(memory.snapshot())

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

    def test_declared_presence_is_schema_bound_and_distinguishes_nullable_paths(self):
        document = {"type": "object"}
        paths = [["options", "review"], ["items", "0", "review"]]
        schema = ToolSchema(document, presence_paths=paths)
        self.assertEqual(schema.digest, ToolSchema(document, presence_paths=list(reversed(paths))).digest)
        self.assertNotEqual(schema.digest, ToolSchema(document).digest)
        with self.assertRaises(ValueError):
            ToolSchema(document, presence_paths=[paths[0], paths[0]])
        with self.assertRaises(ValueError):
            ToolSchema(document, presence_paths=["options.review"])

        review = ("symbol", PRESENCE_DOMAIN, "request", "options", "review")
        item = ("symbol", PRESENCE_DOMAIN, "request", "items", "0", "review")
        for value, expected in (({}, 0), ({"review": None}, 1), ({"review": False}, 2)):
            fields = schema.measure({"options": value, "items": [value]}, context={})
            self.assertEqual((fields[review], fields[item]), (expected, expected))
        fields = schema.measure({"options": None, "items": []}, context={})
        self.assertEqual((fields[review], fields[item]), (0, 0))

    def test_bounded_forecasts_do_not_interpolate_unseen_presence_states(self):
        schema = ToolSchema({"type": "object"}, presence_paths=[["review"]])
        grid = [schema.measure(payload, context={}) for payload in ({}, {"review": {}})]
        discovery = Discovery(grid, bounded_forecast=True)
        discovery.observe("missing", Evidence(0, 0))
        discovery.record("present", discovery.plan(), 1)
        self.assertEqual(discovery.agreements(), [0, 1])
        self.assertIsNone(discovery.forecast_new(schema.measure({"review": None}, context={})))

    def test_optional_integers_compare_only_when_populated(self):
        schema = ToolSchema({}, optional_integer_paths=[["limit"]])
        key = ("optional_integer", "request", "limit")
        guard = ("symbol", PRESENCE_DOMAIN, "request", "limit")
        cap = ("value", "context", "cap")
        missing, explicit_null, zero = [schema.measure(payload, context={"cap": -1})
                                       for payload in ({}, {"limit": None}, {"limit": 0})]
        self.assertEqual([row[guard] for row in (missing, explicit_null, zero)], [0, 1, 2])
        self.assertEqual([row[key] for row in (missing, explicit_null, zero)], [0, 0, 0])
        self.assertNotIn(("value", "request", "limit"), zero)
        rule = compare(cap, "<", key)
        self.assertEqual([rule.holds(row) for row in (missing, explicit_null, zero)], [False, False, True])
        self.assertEqual(schema.measure({"limit": Decimal("0.0")}, context={"cap": -1}), zero)
        for value in (False, 0.0, 0.01, "0", 2**53):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                schema.measure({"limit": value}, context={})

    def test_bounded_optional_integer_uses_populated_bounds_and_preserves_missing(self):
        schema = ToolSchema({}, optional_integer_paths=[["value"]])
        grid = [schema.measure(payload, context={}) for payload in ({}, {"value": 4}, {"value": 6})]
        discovery = Discovery(grid, bounded_forecast=True)
        discovery.observe("missing", Evidence(0, 0))
        check = discovery.plan()
        discovery.record("comparison", check, 1)
        discovery.observe("confirmed", Evidence(3-check.point, 1))
        self.assertEqual(discovery.forecast_new(schema.measure({}, context={})), 0)
        self.assertIsNone(discovery.forecast_new(schema.measure({"value": 0}, context={})))
        self.assertIsNone(discovery.forecast_new(schema.measure({"value": None}, context={})))

    def test_optional_integer_coexists_with_a_separate_exact_decimal(self):
        schema = ToolSchema({}, optional_integer_paths=[["limit"]],
                            decimal_groups=[{"unit": "kg", "places": 1, "paths": [["weight"]]}])
        features = schema.measure({"limit": Decimal("2.0"), "weight": Decimal("0.1")}, context={})
        self.assertEqual(features[("optional_integer", "request", "limit")], 2)
        self.assertEqual(features[("decimal", "kg", "1", "request", "weight")], 1)

    def test_comparison_of_two_optional_integers_requires_both_values(self):
        schema = ToolSchema({}, optional_integer_paths=[["floor"], ["ceiling"]])
        rule = compare(("optional_integer", "request", "floor"), "<", ("optional_integer", "request", "ceiling"))
        arguments = ({"floor": 0, "ceiling": 1}, {"ceiling": 1}, {"floor": -1, "ceiling": None},
                     {"floor": 1, "ceiling": 0}, {})
        self.assertEqual([rule.holds(schema.measure(payload, context={})) for payload in arguments],
                         [True, False, False, False, False])

    def test_declared_text_lengths_keep_unicode_units_and_presence_separate(self):
        path = ["items", "0", "text"]
        schema = ToolSchema({}, text_length_paths=[path])
        guard = ("symbol", PRESENCE_DOMAIN, "request", *path)
        def measure(string):
            return schema.measure({"items": [{"text": string}]}, context={"limit": -1})
        nfd = measure("e\u0301😀")
        nfc = measure("é😀")
        units = [("text_length", unit, "request", *path) for unit in (
            "codepoints", "utf8_bytes", "utf16_units", "nfc_utf8_bytes")]
        self.assertEqual([nfd[key] for key in units], [3, 7, 4, 6])
        self.assertEqual([nfc[key] for key in units], [2, 6, 3, 6])
        self.assertNotEqual(schema.digest, ToolSchema({}).digest)
        missing = schema.measure({"items": []}, context={"limit": -1})
        null, empty = measure(None), measure("")
        self.assertEqual([row[guard] for row in (missing, null, empty)], [0, 1, 2])
        positive = compare(("value", "context", "limit"), "<", units[1])
        self.assertEqual([positive.holds(row) for row in (missing, null, empty)], [False, False, True])
        for value in (12, ["not-a-string"], "\ud800"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                measure(value)

    def test_different_encodings_of_one_text_path_are_one_approved_intervention(self):
        schema = ToolSchema({}, text_length_paths=[["text"]])
        points = [schema.measure({"text": text, "other": otherwise}, context={})
                  for text, otherwise in (("a", 0), ("e\u0301😀", 0), ("e\u0301😀", 1))]
        study = Discovery(points)
        study.observe("seed", Evidence(0, 0))
        plan = study.plan()
        self.assertEqual((plan.anchor, plan.point), (0, 1))

    def test_optional_value_placeholder_cannot_be_a_learned_relation_input(self):
        projection = RelationProjection.load({"capability": ["value", "request", "kind"],
            "input": ["optional_integer", "request", "quantity"],
            "contexts": [["value", "request", "override"], ["instrument", "policy"]]})
        points = [{("value", "request", "kind"): 0, ("value", "request", "override"): 0,
                   ("optional_integer", "request", "quantity"): 0,
                   ("symbol", PRESENCE_DOMAIN, "request", "quantity"): 0}]
        with self.assertRaisesRegex(ValueError, "always-measured"):
            projection.validate(points, [("instrument", "policy")])


ACTIVE = ("value", "request", "active")
QUANTITY = ("value", "request", "quantity")


class ConditionalReader(Reader):
    def decode_joint_hypothesis_forecast(self, descriptor, masses):
        return sum(masses[1::2])


class ConditionEvidence(unittest.TestCase):
    def setUp(self):
        self.points = [{ACTIVE: 1, QUANTITY: level} for level in range(4) for _ in range(8)]
        self.requests = [{"payload": {"quantity": point[QUANTITY], "active": 1}, "context": {}} for point in self.points]
        self.columns = {name: [point >> bit & 1 for point in range(len(self.points))]
                        for bit, name in enumerate(("c", "b", "a"))}
        self.events = [(str(point), Evidence(point, ((188 if point < 16 else 60) >> (point % 8)) & 1, "intervention"))
                       for point in range(len(self.points))]

    @staticmethod
    def independent(identities):
        return {identity: f"provider-{identity}" for identity in identities}

    def test_threshold_needs_independent_guard_and_role_evidence(self):
        grid = RequestConditionGrid(self.points, ACTIVE, self.columns, self.events, self.requests)
        candidate, masks, roles = grid.qualify(self.independent)[0]
        self.assertEqual((candidate.field, candidate.threshold, masks), (QUANTITY, 2, (60, 188)))
        self.assertEqual(roles, (("a", "b"), ("a", "b", "c")))

        def shared(identities):
            return dict.fromkeys(identities, "same-provider")

        self.assertIsNone(grid.qualify(shared)[0])
        plan = grid.next_query(Discovery(self.points), shared)
        self.assertEqual(plan.independent_of_sources, ("same-provider",))
        self.assertTrue(plan.joint_hypothesis)
        self.assertEqual(grid.qualify(lambda _: {}), (None, None))

    def test_withdrawal_makes_boundary_ambiguous_again(self):
        missing = 16 + 7
        remaining = [(identity, event) for identity, event in self.events if event.point != missing]
        grid = RequestConditionGrid(self.points, ACTIVE, self.columns, remaining, self.requests)
        self.assertIsNone(grid.qualify(self.independent)[0])
        plan = grid.next_query(Discovery(self.points), self.independent)
        self.assertEqual(plan.point, missing)
        repaired = RequestConditionGrid(self.points, ACTIVE, self.columns, remaining + [self.events[missing]], self.requests)
        self.assertEqual(repaired.qualify(self.independent)[0][0].threshold, 2)

    def test_uniform_evidence_does_not_invent_a_threshold(self):
        uniform = [(str(point), Evidence(point, (188 >> (point % 8)) & 1, "intervention"))
                   for point in range(len(self.points))]
        grid = RequestConditionGrid(self.points, ACTIVE, self.columns, uniform, self.requests)
        candidate, masks, _ = grid.qualify(self.independent)[0]
        self.assertIsNone(candidate.field)
        self.assertEqual(masks, (188,))
        self.assertIsNone(grid.next_query(Discovery(self.points), self.independent))

    def test_raw_confounder_cannot_support_a_threshold(self):
        requests = [{**request, "context": {"hidden": "first" if point < 16 else "other"}}
                    for point, request in enumerate(self.requests)]
        grid = RequestConditionGrid(self.points, ACTIVE, self.columns, self.events, requests)
        self.assertIsNotNone(grid.complete_tables())
        self.assertEqual(grid.qualify(self.independent), (None, None))

    def test_context_condition_matches_the_rest_of_the_raw_request(self):
        field = ("value", "context", "site", "depth")
        points = [{ACTIVE: 1, field: point[QUANTITY]} for point in self.points]
        requests = [{"payload": {"active": 1}, "context": {"site": {"depth": point[field]}}} for point in points]
        grid = RequestConditionGrid(points, ACTIVE, self.columns, self.events, requests)
        candidate, masks, _ = grid.qualify(self.independent)[0]
        self.assertEqual((candidate.field, candidate.threshold, masks), (field, 2, (60, 188)))

        confounded = [{**request, "payload": {"active": 1, "backend": "edge" if point < 16 else "core"}}
                      for point, request in enumerate(requests)]
        unpaired = RequestConditionGrid(points, ACTIVE, self.columns, self.events, confounded)
        self.assertIsNotNone(unpaired.complete_tables())
        self.assertEqual(unpaired.qualify(self.independent), (None, None))

    def test_contrast_priority_distinguishes_known_outcomes_before_unread_cells(self):
        candidate = Candidate(None, None, {4: 0, 5: 0})
        evidence = [(candidate, ({0: 0, 2: 1},), 64), (candidate, ({0: 1, 3: 0, 4: 0, 5: 1},), 16)]
        profiles = {4: 0, 5: 1}
        self.assertEqual(distinguishing_point(evidence, profiles, set()), 5)
        self.assertEqual(distinguishing_point(evidence, profiles, set(), prioritize_contrasts=True), 4)

    def test_comparison_preserves_a_qualified_conditional_reference(self):
        points = [{**point, ("value", "request", "kind"): 0} for point in self.points]
        projection = RelationProjection.load({"capability": ["value", "request", "kind"], "input": list(ACTIVE),
                                             "contexts": [["instrument", "*"], ["instrument", "*"]]})
        identities = [f"{point:064x}" for point in range(len(points))]
        options = {"instrumentation": {"purpose": "test", "channels": dict.fromkeys(self.columns, "read")},
                   "bind_policy_version": True, "require_versioned_measurements": True, "require_execution_receipts": True,
                   "joint_hypothesis_readout": True, "adaptive_joint_probes": True, "require_complete_joint_grid": True,
                   "three_role_joint_readout": True, "discover_request_condition": True, "condition_requests": self.requests,
                   "learned_memory_comparison": True}
        model = SchemaRTM(ConditionalReader(), "conditional", points, relation_projection=projection,
                          hypothesis_prior={"one-context": .25, "conjunction": .5, "exclusive": .25},
                          request_identities=identities, **options)
        memory = model.fresh_projection([[identity, event.snapshot()] for identity, event in self.events],
                                        measurements=self.columns)
        readings = {name: column[7] for name, column in self.columns.items()}
        learned, reference = memory.memory_comparison(points[7], readings, identities[7], self.independent)
        self.assertIsNone(learned)
        self.assertEqual(reference["request_condition"], {"path": ["quantity"], "operator": "<", "threshold": 2})
        self.assertEqual(reference["probability"], 1.0)

    def test_replay_rejects_a_change_to_the_bound_condition_probe_order(self):
        points = [{**point, ("value", "request", "kind"): 0} for point in self.points]
        projection = RelationProjection.load({"capability": ["value", "request", "kind"], "input": list(ACTIVE),
                                             "contexts": [["instrument", "*"], ["instrument", "*"]]})
        options = {"instrumentation": {"purpose": "test", "channels": dict.fromkeys(self.columns, "read")},
                   "bind_policy_version": True, "require_versioned_measurements": True, "require_execution_receipts": True,
                   "joint_hypothesis_readout": True, "adaptive_joint_probes": True, "require_complete_joint_grid": True,
                   "three_role_joint_readout": True, "discover_request_condition": True, "condition_requests": self.requests,
                   "relation_projection": projection, "hypothesis_prior": {"one-context": .25, "conjunction": .5, "exclusive": .25},
                   "request_identities": [f"{point:064x}" for point in range(len(points))]}
        original = SchemaRTM(ConditionalReader(), "conditional", points, **options)
        preferred = SchemaRTM(ConditionalReader(), "conditional", points, prioritize_condition_contrasts=True, **options)
        compound = SchemaRTM(ConditionalReader(), "conditional", points, compound_request_conditions=True, **options)
        self.assertTrue(preferred.replay(preferred.snapshot()).prioritize_condition_contrasts)
        self.assertFalse(original.replay(original.snapshot()).prioritize_condition_contrasts)
        self.assertTrue(compound.replay(compound.snapshot()).compound_request_conditions)
        with self.assertRaisesRegex(ValueError, "Snapshot schema"):
            preferred.restore(original.snapshot())
        with self.assertRaisesRegex(ValueError, "Snapshot schema"):
            compound.restore(original.snapshot())
        with self.assertRaisesRegex(ValueError, "Snapshot schema"):
            original.restore(compound.snapshot())
