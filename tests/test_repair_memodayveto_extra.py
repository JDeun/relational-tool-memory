"""Count actual third queries under a single prospective budget."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaythird_store import collect
from test_repair_memodaythird_store import _reference, _trial


class TestOneBudget(unittest.TestCase):
    def test_one_quarter(self):
        args, panel, plan = _trial()
        log = []
        db = sqlite3.connect(":memory:")
        db.set_trace_callback(log.append)
        with patch.object(sqlite3, "connect", return_value=db):
            extra = collect(panel, plan, *args, methods=1)
        _, values = _reference(args, panel, plan["sku"])
        np.testing.assert_array_equal(extra, np.where(plan["selected"][:1], values, -1))
        self.assertEqual(
            sum("JOIN current_account" in q for q in log), len(values) // 4
        )
        with self.assertRaises(ValueError):
            collect(panel, plan, *args, methods=2)
