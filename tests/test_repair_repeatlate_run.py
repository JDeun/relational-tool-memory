import unittest
from unittest.mock import patch

import rtm_repair_latepair_run as old
import rtm_repair_repeatlate_run as r


class Frozen(unittest.TestCase):
    def test_same_capture(self):
        with patch.object(r, "run") as run:
            r.collect("gemma", "model", "input", "out")
        run.assert_called_once_with(
            "gemma",
            "model",
            "input",
            "out",
            "cuda",
            source=r.src,
            base=7201,
            capture_fn=old.capture,
            layout=old.LAYOUT,
        )
        self.assertEqual(len(old.old.SCENES) + len(old.EXTRA), 44)
