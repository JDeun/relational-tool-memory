import unittest
from unittest.mock import patch

import rtm_repair_blindpair_policy as p


class Controls(unittest.TestCase):
    def test_pinned_transfer(self):
        with (
            patch.dict(p.PINS, {7154: "a", 7155: "b"}),
            patch.object(p.frozen, "predict") as call,
        ):
            meta, _ = p.report()
            call.assert_called_once_with(p.src, 7153)
            self.assertEqual(len(meta["methods"]), 55)
            self.assertEqual(meta["sources"], [p.PINS[7153], "a", "b"])
