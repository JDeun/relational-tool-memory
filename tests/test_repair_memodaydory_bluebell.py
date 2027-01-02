import unittest

import rtm_repair_memodaydory_bluebell as b


class TestPredictions(unittest.TestCase):
    def test_missing(self):
        with self.assertRaises(ValueError):
            b.predict({"weighted": []}, {})

    def test_truncated(self):
        with self.assertRaises(ValueError):
            b.predict(
                {k: [] for k in ("weighted", "same", "uniform", "edited")},
                {"contexts": []},
            )
