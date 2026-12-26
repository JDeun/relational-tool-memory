"""Artificial assignments only. No physical panel responses or target keys."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_boundwrite_score as primary
import rtm_repair_memodaydory_mistake_prepare as roles
from rtm_repair_memodaydory_boundwrite_check import check
from rtm_repair_memodaydory_boundwrite_run import schedule


class TestBoundWriteScore(unittest.TestCase):
    def setUp(self):
        # Redirect both the aggregate and loop-based reconstruction.
        fake = roles.design(6124)
        mock = patch.object(roles, "design", return_value=fake)
        mock.start()
        self.addCleanup(mock.stop)
        yes, self.conflict, _ = roles.targets(6124)
        self.expected = np.where(yes, 1.0, -1.0).astype(np.float32)
        scores = np.tile(-self.expected, (17, 1, 1, 1))
        for j in range(17):
            k = 40 + j
            scores[j].flat[:k] = self.expected.ravel()[:k]
        scores[12] = self.expected
        scores[13] = self.expected
        self.raw = {
            "scores": scores,
            "order": schedule(),
            "ns": np.tile(np.arange(1, 9, dtype=np.int64), (17, 1)) * 100,
            "baseline": np.full((17, 8), 199, np.int64),
            "peak": np.full((17, 8), 200, np.int64),
            "lengths": np.full((8, 8), 35, np.int64),
            "cosine": np.stack((np.ones((8, 8)), np.full((8, 8), -0.75))),
            "normError": np.zeros((2, 8, 8)),
        }

    def test_separate_direction_and_cost(self):
        def verify():
            scored = primary.evaluate(self.raw)
            self.assertTrue(check(self.raw, scored)["reproduced"])
            return scored

        scored = verify()
        self.assertEqual(scored["bestDirect"], 16)
        self.assertTrue(scored["superior"])
        self.assertFalse(scored["relation"])
        self.assertEqual(scored["cosineMean"], [1.0, -0.75])
        self.raw["scores"][13, 0, 0, 0] *= -1
        self.raw["peak"][12, 0] = 210
        self.assertTrue(verify()["relation"])
        self.assertTrue(verify()["cost"])
        self.raw["peak"][12, 0] += 1
        self.assertFalse(verify()["cost"])
        self.assertFalse(verify()["superior"])

    def test_zero_counts_and_ties(self):
        self.raw["scores"][12] = -self.expected
        self.raw["scores"][15] = self.raw["scores"][16]
        self.raw["ns"][15, 0] += 1
        scored = primary.evaluate(self.raw)
        self.assertTrue(check(self.raw, scored)["reproduced"])
        self.assertIsNone(scored["perCorrect"][12])
        self.assertEqual(scored["bestDirect"], 16)
        self.raw["ns"][15, 0] -= 1
        self.assertEqual(primary.evaluate(self.raw)["bestDirect"], 15)

    def test_reject_corruption(self):
        scored = primary.evaluate(self.raw)
        for key, bad in (
            ("cosine", 1.1),
            ("cosine", np.nan),
            ("normError", 2e-5),
            ("normError", -1e-6),
            ("order", 50),
        ):
            data = {**self.raw, key: self.raw[key].copy()}
            data[key].flat[-1] = bad
            for func in (primary.evaluate, lambda raw: check(raw, scored)):
                with (
                    self.subTest(field=key),
                    self.assertRaises((AssertionError, ValueError)),
                ):
                    func(data)
        for key, value in [
            ("relation", True),
            ("hits", [42] * 17),
            ("normMaxError", [1.0, 0.0]),
        ]:
            with self.assertRaises((AssertionError, ValueError)):
                check(self.raw, {**scored, key: value})

    def test_synthetic_endpoints_replay_and_reversion(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import rtm_regex_alert as io
        import rtm_repair_memodaydory_revert as revert
        import rtm_repair_memodaydory_sentinelscore as sentinel
        import rtm_repair_memodaydory_swap as swap

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for key in ("questions", "frozen"):
                (folder / (key + ".npz")).write_bytes(key.encode())
            q = io.sha(folder / "questions.npz")
            fit = {"coefficients": io.sha(folder / "frozen.npz")}
            (folder / "fit.json").write_text(json.dumps(fit))
            path = folder / "boundwrite.json"
            with redirect_stdout(StringIO()):
                io.save(path, primary.expected(fit["coefficients"]), self.raw)
            digest = io.sha(path)
            n = 11
            p = np.ones((n, 3, 2, 4, 5, 32), np.int8)
            bank = {
                "old": np.ones((n, 32), np.int8),
                "truth": -np.ones((n, 2, 32), np.int8),
                "pred": p,
                "ns": np.full((*p.shape[:-1], 2), 4000, np.int64),
            }
            with (
                patch.object(primary, "QUESTIONS", q),
                patch.object(primary, "prepare", return_value=fit),
                patch.object(sentinel.source, "load", return_value=bank),
                patch.object(
                    sentinel.replay, "verify", return_value={"reproduced": True}
                ),
            ):
                for verify, stem in [(False, "scores"), (True, "check")]:
                    result = primary.report(folder, digest, verify)
                    (folder / (stem + ".json")).write_text(json.dumps(result))
                args = (folder, sentinel.CAPTURE, folder, digest)
                combined = sentinel.report(*args, False)
                (folder / "boundwrite-scores.json").write_text(json.dumps(combined))
                restored = sentinel.report(*args, True)
                self.assertTrue(restored["crossing"]["restored"])
                self.assertEqual(restored["crossing"]["arms"], 17)
                self.assertEqual(swap.report(folder, digest)["full"][12], 8)
                limit = revert.report(folder, digest)
                self.assertFalse(limit["retrospective"])
                self.assertEqual(limit["paths"]["boundedDrop_rtm"]["upper"], [64] * 4)
                with self.assertRaises(ValueError):
                    primary.report(folder, "0" * 64, True)
