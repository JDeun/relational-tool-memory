import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_hazelviewtern as x


class TestCell(unittest.TestCase):
    def test_lock(self):
        seed = 257166001
        params = x.d.fit(seed)
        row = x.validate(seed, 7, *params)
        self.assertEqual(
            row["diag"]["gainR"], row["scores"]["memory"][2] - row["scores"]["value"][2]
        )
        self.assertEqual(
            row["diag"]["gainD"],
            row["scores"]["analytic"][2] - row["scores"]["valuefull"][2],
        )

    def test_third(self):
        with (
            patch.object(x.g, "value", return_value=x.np.array([0.4, 0.4, 0.6])),
            patch.object(x.d, "expected", side_effect=AssertionError),
        ):
            self.assertEqual(x.fixed(None, None, None, None, None, None, None, None), 2)
            self.assertEqual(
                x.diagnose(None, None, None, None, None, None, None, None), 2
            )
