import unittest
from unittest.mock import patch

import rtm_repair_memoagreecheck_score as p


class Order(unittest.TestCase):
    def test_lock(self):
        for key in (8206, 8209, 8212):
            ids = {8206: p.LOCK, 8209: p.SECOND_LOCK, 8212: p.THIRD_LOCK}
            ids[key] = "damaged"
            with (
                patch.dict(p.PINS, ids),
                patch.object(p.io, "load") as read,
                self.assertRaises(ValueError),
            ):
                p.report()
            read.assert_not_called()
