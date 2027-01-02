import unittest
from unittest.mock import patch

import rtm_repair_memolinkexpand_score as p


class Lock(unittest.TestCase):
    def test_freeze(self):
        with patch.dict(p.PINS, {8152: "modified"}), self.assertRaises(ValueError):
            p.report()
