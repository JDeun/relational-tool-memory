import unittest

import rtm_repair_memodaydory_begonia as b


class TestFrozenChoices(unittest.TestCase):
    def test_constant(self):
        out = b.freeze(
            {"pilot": [{"source": [1, 0], "mix": [0, 0, 0]}]}, [(1, 0, 0), (0, 1, 0)]
        )
        self.assertEqual(out["guesses"]["pilot"], [[1, 0]])
        self.assertEqual(out["predictions"]["pilot"]["mix"], ("35",))
        self.assertEqual(out["stops"]["pilot"]["mix"], ("00",))

    def test_no_source_leak(self):
        a = {"source": [1, 0], "high": [1, -1, -1]}
        c = {**a, "source": [0, 1]}
        vals = b.freeze({"pilot": [a, c]}, [(0, 1, 0)])["predictions"]["pilot"]["high"]
        self.assertEqual(vals[0], vals[1])
