import unittest
from unittest.mock import patch

import rtm_repair_memolinkfeedback_verify as p


class Verify(unittest.TestCase):
    def test_missing_raw(self):
        with (
            patch.dict(p.PINS, {8176: "invalid"}),
            patch.object(p.io, "load", side_effect=ValueError("bad hash")) as reader,
            self.assertRaisesRegex(ValueError, "bad hash"),
        ):
            p.report()
        reader.assert_called_once_with(p.p.DEST, "invalid")
