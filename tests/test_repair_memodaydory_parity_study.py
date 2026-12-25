"""No held calls. Check withdrawal and conditional forecast separation."""

import json
import unittest

from rtm_repair_memodaydory_parity_study import forecast, predict, score


class Audit(unittest.TestCase):
    def test_revision(self):
        records = [(x, k, bool(k & (x % 2))) for x in range(5) for k in (0, 1)]
        known = forecast(records, 7)
        self.assertTrue(known["effect"]["fit"])
        self.assertEqual(known["paths"][1]["exact"], [1.0, 0.0])
        error = records.copy()
        error[1] = (0, 1, True)
        wrong = forecast(error, 7)
        self.assertFalse(wrong["effect"]["fit"])
        self.assertEqual(wrong["paths"][1]["exact"], [0.5, 0.5])
        del error[1]
        with self.assertRaises(ValueError):
            forecast(error, 7)
        error.append(records[1])
        self.assertEqual(forecast(error, 7), known)
        with self.assertRaises(ValueError):
            forecast(error, 1)

    def test_exclusion(self):
        tools = [
            {(x, k): bool(((x * t + 1) % 2) ^ k) for x in range(6) for k in range(2)}
            for t in range(8)
        ]
        original = predict(tools)
        results = score(original, tools)
        json.dumps(results, allow_nan=False)
        self.assertEqual(results["arms"]["opposite"]["hits"], 96)
        self.assertEqual(results["arms"]["copy"]["hits"], 0)
        self.assertEqual(results["effectPairs"], 48)
        self.assertEqual(results["fitPairs"], 48)
        self.assertFalse(results["screen"])
        tools[2][3, 0] = not tools[2][3, 0]
        changed = predict(tools)
        self.assertEqual(original["predictions"][2][3], changed["predictions"][2][3])
        self.assertNotEqual(original["predictions"][2][2], changed["predictions"][2][2])
