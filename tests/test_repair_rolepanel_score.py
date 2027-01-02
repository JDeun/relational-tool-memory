import unittest
from unittest.mock import patch

import rtm_repair_rolepanel_score as score


class ScoreLock(unittest.TestCase):
    def test_reject_wrong_policy(self):
        with patch.dict(score.PINS, {7015: "other"}), self.assertRaises(ValueError):
            score.report()
