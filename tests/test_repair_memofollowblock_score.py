import unittest
from unittest.mock import patch

import rtm_repair_memofollowblock_score as p


class Lock(unittest.TestCase):
    def test_freeze(self):
        with patch.dict(p.PINS, {8185: "modified"}), self.assertRaises(ValueError):
            p.report()

    def test_both_decisions_required_before_grading(self):
        with (
            patch.dict(p.PINS, {8185: p.LOCK, 8188: "modified"}),
            patch.object(p.io, "load") as read,
            self.assertRaisesRegex(ValueError, "check selection"),
        ):
            p.report()
        read.assert_not_called()

    def test_both_artifacts_hashed_before_target_access(self):
        with (
            patch.dict(p.PINS, {8185: p.LOCK, 8188: p.CHECK_LOCK}),
            patch.object(p.io, "load", side_effect=ValueError("damaged")) as read,
            self.assertRaisesRegex(ValueError, "damaged"),
        ):
            p.report()
        read.assert_called_once_with(p.CHECK_PATH, p.CHECK_LOCK)
