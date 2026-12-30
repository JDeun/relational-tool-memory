import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_ridgeoakgull as d


class TestIntervention(unittest.TestCase):
    def test_restricted(self):
        self.assertEqual(d.actions((0, 1, 1), "cell"), (0,))
        self.assertEqual(d.actions((1, 0, 1), "cell"), (0, 2))
        self.assertEqual(d.actions((1, 0, 1), "direction"), (0, 1))

    def test_live(self):
        seed = 256766001
        params = d.fit(seed)
        with patch.object(d.u, "step", side_effect=AssertionError):
            trace = d.collect(seed, 5, *params[:2], "memory")
        self.assertTrue(
            all(len(s.calls["same"]) == 2 and not s.done for _, s, *_ in trace)
        )
        row = d.validate(seed, 6, *params)
        self.assertEqual(row["scores"]["same"][3], 0)
        self.assertEqual(row["scores"]["cross"][3], row["scores"]["analytic"][3])
