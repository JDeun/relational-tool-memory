import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_snipe as s


class Snipe(unittest.TestCase):
    def test_only_teacher(self):
        with patch.object(s.r, "train", return_value=None) as runner:
            d = {"seed": 2, "teacher": {"seed": 2}, "raw": True}
            s.train(d, 16)
            runner.assert_called_once_with(d["teacher"], 16)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            s.train({"seed": 1, "teacher": {"seed": 2}}, 12)
