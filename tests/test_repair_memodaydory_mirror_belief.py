import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rtm_repair_memodaydory_mirror_belief as belief
import rtm_repair_memodaydory_mirror_calls as calls
from rtm_repair_memodaydory_mirror_study import metrics
from rtm_repair_memodaydory_mirror_tool import Device


class Controls(unittest.TestCase):
    def test_visible_only(self):
        seen = []

        def fake(u, k):
            self.assertNotEqual((u, k), (2, 1))
            seen.append((u, k))
            return (u & 1) ^ (k * (u >> 2))

        raw, plan, out = calls.episode(fake, 2)
        self.assertEqual(len(raw), 13)
        self.assertEqual(len(set(seen)), 13)
        self.assertEqual(plan, "0")
        self.assertEqual(out["same"], out["active"])
        self.assertEqual(out["other"], "?????")
        self.assertEqual(out["onlyOne"], "?????")
        self.assertEqual(out["unstructured"], "?????")
        self.assertEqual(out["noAnchor"], "?????")

    def test_independent_laws(self):
        ev = ((4, 0, 1), (4, 1, 0), (2, 0, 1))
        self.assertEqual(belief.infer(2, ev, True), "?")
        self.assertEqual(belief.infer(2, ev), "1")
        self.assertEqual(belief.infer(2, ev[:-1]), "?")
        self.assertEqual(belief.infer(2, ev[1:]), "?")

    def test_no_leak(self):
        for rows in [
            ((2, 1, 0),),
            ((4, 1, 0), (4, 1, 1)),
            ((6, 1, 1), (6, 0, 1)),
            ((3, 0, 1.0),),
        ]:
            with self.assertRaises(ValueError):
                belief.infer(2, rows)
        with self.assertRaises(ValueError):
            belief.select(4, ())

    def test_plan_is_not_index_order(self):
        for x in range(2, 6):
            self.assertEqual(belief.select(x, ((x, 0, 0),)), x ^ 6)

    def test_reversible(self):
        for bit in (0, 1):
            past = ((5, 0, 0),)
            query = ((3, 0, 0), (3, 1, bit))
            s = belief.replay(5, past, query, "active")
            self.assertEqual(s[0] + s[3], "??")
            self.assertEqual(s[1], s[4])
            self.assertNotEqual(s[1], s[2])
            self.assertEqual(belief.replay(5, past, query, "onlyOne"), "?????")

    def test_bounds(self):
        with self.assertRaises(TypeError):
            Device(1, True, False)
        for args in [(0, 4, False), (2, 16, True), (256, 0, False)]:
            with self.assertRaises(ValueError):
                Device(*args)
        for args in [(8, 0), (1, 2), (-1, 0), (0, True)]:
            with self.assertRaises(ValueError):
                Device(1, 0, False)(*args)
        self.assertEqual(
            metrics(["?", "1", "0"], ["0", "0", "0"], 0),
            {"abstentions": 1, "answeredHits": 1, "brier": 1.25 / 3},
        )

    def test_seal(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            (d / "predictions.json").write_text("opaque")
            with (
                patch.object(
                    calls, "environments", side_effect=AssertionError("read target")
                ),
                self.assertRaises(ValueError),
            ):
                calls.run(d, "observe", "invalid")
            self.assertFalse((d / "targets.json").exists())
