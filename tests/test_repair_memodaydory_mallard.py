import unittest
from types import SimpleNamespace

import rtm_repair_memodaydory_mallard as mallard


class TestMallard(unittest.TestCase):
    def test_only_chosen_answers_matter(self):
        d = SimpleNamespace(
            action="V", history=(0,), answers={"stop": "++", "V-": "-+", "V+": "--"}
        )
        self.assertEqual(mallard.signature(d), ("V", "-+", "--"))
        d.action = "stop"
        self.assertEqual(mallard.signature(d), ("stop", "++"))

    def test_field_order(self):
        self.assertEqual(mallard.corrections("ABCSUL"), (32, 16, 8, 4, 2, 1))
        self.assertEqual(mallard.corrections("SUL"), (4, 2, 1))
        self.assertEqual(mallard.corrections("none"), ())

    def test_last_distinction_requires_two_corrections(self):
        outputs = ["a"] * 7 + ["b"]
        result = mallard.refine(outputs, (1, 2, 4))
        self.assertEqual(result["counts"], [2, 5, 8])
        self.assertEqual(result["depth"], 2)
        self.assertEqual(result["bits"], 3)
        self.assertEqual(result["classes"], list(range(8)))

    def test_restricted_correction(self):
        outputs = ["b", "b", "b", "a"]
        self.assertEqual(mallard.refine(outputs, ())["depth"], 0)
        self.assertEqual(mallard.refine(outputs, (1,))["classes"], [0, 0, 1, 2])
        with self.assertRaises(ArithmeticError):
            mallard.verify(outputs, [0, 0, 0, 1], (1,))
        self.assertEqual(mallard.refine(["a", "a"], (1,))["bits"], 0)
