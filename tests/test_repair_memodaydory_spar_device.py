"""SPAR structural and hand-built fixtures. No experimental panel execution."""

import unittest
from collections import Counter
from itertools import product
from unittest.mock import call, patch

import rtm_repair_memodaydory_spar_device as d

SEED = b"x" * 32


def fixture(secret, t, purpose, count):
    if secret != SEED or t != 93:
        raise AssertionError("This fixture is outside the live tool domain")
    if purpose.startswith("permute/"):
        return 0
    return {
        "shared": 1,
        "notice-error": 1,
        "previous-baseline": 1,
        "current-baseline": 0,
    }[purpose.split("/")[-1]]


class SparDevice(unittest.TestCase):
    def test_schema_without_rendering(self):
        self.assertEqual(len(set(d._TOOLS)), 16)
        self.assertEqual(len(d._FACTORS), 16)
        self.assertEqual(set(d._FACTORS), set(product((0, 1), repeat=4)))
        self.assertEqual(list(d._tools(True)), list(range(8)))
        self.assertEqual(list(d._tools(False)), list(range(8, 16)))
        self.assertEqual(len(d._FRAMES), 8)
        for pair in d._FRAMES:
            self.assertEqual(len(pair), 2)
            for notice, extra, clauses in pair:
                for options in (notice, extra, *clauses):
                    self.assertEqual(len(set(options)), 2)
                for literal in (*clauses[0], *clauses[1]):
                    self.assertEqual(literal.count("{}"), 1)
        for ko in (0, 1):
            train = {x[ko] for x in d._FRAMES[:4]}
            validation = {x[ko] for x in d._FRAMES[4:]}
            self.assertTrue(train.isdisjoint(validation))

    def test_invalid_inputs(self):
        for value in (None, b"", SEED[:-1], SEED + b"0", "x" * 32, bytearray(SEED)):
            with self.assertRaises(ValueError):
                d._validate(value)
        for value in (None, 1, 0, "train"):
            with self.assertRaises(ValueError):
                d._tools(value)
        for value in (-1, 2, False, "1"):
            with self.assertRaises(ValueError):
                d._Source(value, 0)
            with self.assertRaises(ValueError):
                d._Source(0, 1)(1, value)

    def test_uniform_digit_domain(self):
        with patch.object(
            d.hmac, "digest", side_effect=[b"\xff" * 32, b"\xf0\x2a"]
        ) as digest:
            self.assertEqual(d._draw(SEED, 93, "toy", 20), 2)
            digest.assert_called_with(SEED, b"spar-v1/93/toy/1", "sha256")

    def test_single_source_intervention(self):
        for shared, baseline in product((0, 1), repeat=2):
            source = d._Source(shared, baseline)
            self.assertEqual(
                d._observe(source),
                [baseline, baseline ^ shared, baseline ^ (1 - shared)],
            )
            self.assertEqual(source(1, 1), 1 - baseline)
        with patch.object(d, "_Source") as source:
            d._observe(source)
            self.assertEqual(
                source.call_args_list, [call(0, 0), call(1, 0), call(0, 1)]
            )

    @patch.object(d, "_draw", side_effect=fixture)
    def test_balanced_toy_allocation(self, draw):
        # No experimental names, text, seed draws or targets.
        assigned = d._permutation(SEED, 93)
        self.assertEqual(
            Counter(assigned), Counter({k: 4 for k in product((0, 1), repeat=2)})
        )
        self.assertEqual(
            [c.args[3] for c in draw.call_args_list], list(range(16, 1, -1))
        )
        with patch.object(d, "_permutation", return_value=assigned):
            rows = list(d._rows(SEED, [93]))
        self.assertEqual(len(rows), 32)
        for i, (corr, active, alias, announced) in enumerate(d._FACTORS):
            direction, unrelated = assigned[i]
            for ko in range(2):
                self.assertEqual(
                    rows[2 * i + ko],
                    (93, [active, alias, direction, announced, unrelated, corr, ko]),
                )

    def test_semantic_order_with_toy_templates(self):
        terms = (("AA", "BB"), ("CC", "DD"))
        frame = (
            ("same", "changed"),
            ("black", "white"),
            (("do {}", "avoid {}"), ("now {}", "once {}")),
        )
        for row in product((0, 1), repeat=7):
            active, alias, direction, change, nuisance, correction, _ko = row
            marker, notice, *clauses = d._render("Toy", frame, terms, row)
            self.assertIn("Toy", marker)
            self.assertEqual(notice.split(), [frame[0][change], frame[1][nuisance]])
            self.assertEqual(
                clauses[active].split(),
                [("do", "now")[correction], terms[alias][direction]],
            )
            self.assertEqual(
                clauses[1 - active].split(),
                [("avoid", "once")[correction], terms[alias][1 - direction]],
            )

    def test_notice_disagreement_rate(self):
        for change in (0, 1):
            wrong = 0
            for digit in range(20):

                def draw(secret, t, purpose, count, digit=digit):
                    if purpose.endswith("notice-error"):
                        self.assertEqual(count, 20)
                        return digit
                    return fixture(secret, t, purpose, count)

                with patch.object(d, "_draw", side_effect=draw):
                    old, new = d._transition(SEED, 93, 0, change)
                self.assertEqual(old, [1, 0, 1])
                self.assertEqual(new[0], 0)
                self.assertEqual(new[2], 1 - new[1])
                wrong += new[1] != (1 ^ change)
            self.assertEqual(wrong, 1)

    def test_toy_calls_share_across_languages(self):
        with (
            patch.object(d, "_FACTORS", [(0, 0, 0, 1)]),
            patch.object(d, "_tools", return_value=[93]),
            patch.object(d, "_draw", side_effect=fixture) as draw,
        ):
            recorded = d.calls(SEED, True)
        self.assertEqual(recorded, [[[1, 0, 1], [0, 0, 1]]] * 2)
        self.assertEqual(draw.call_count, 4)
        recorded[0][1][0] = 1
        self.assertEqual(recorded[1][1][0], 0)
