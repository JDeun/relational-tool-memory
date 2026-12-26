import unittest
from unittest.mock import patch

import rtm_repair_freshgate_score as s


class TestFrozen(unittest.TestCase):
    def test_reject_changed_lock(self):
        with (
            patch.dict(s.PINS, {7138: "wrong"}),
            self.assertRaisesRegex(ValueError, "Unregistered predictions"),
        ):
            s.report()

    def test_input_order(self):
        fixed = {"decision": 1, "state": 2, "mix": 4, "noise": 5}
        with (
            patch.dict(s.PINS, {7138: s.LOCK, 7137: "v"}),
            patch.object(
                s.io, "load", side_effect=[{"index": 3}, fixed, {"passed": 6}]
            ),
            patch.object(s.earlier, "evaluate") as ev,
        ):
            m, _ = s.report()
            ev.assert_called_once_with(1, 2, 3, 4, 5, 6)
            self.assertEqual(m["sources"], [s.PINS[7132], "v", s.LOCK])
            self.assertEqual(len(m["readers"]), 23)
