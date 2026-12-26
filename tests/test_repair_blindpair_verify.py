import unittest
from unittest.mock import patch

import rtm_repair_blindpair_verify as v


class Reconstruction(unittest.TestCase):
    def test_new_captures(self):
        with (
            patch.dict(v.PINS, {i: str(i) for i in range(7153, 7158)}),
            patch.object(v.frozen, "replay") as run,
        ):
            m, _ = v.report()
            run.assert_called_once_with(v.src, 7153, v.score.p.DEST, v.score.DEST)
            self.assertEqual(m["run"], 7158)
            self.assertEqual(m["sources"][-1], "7157")
