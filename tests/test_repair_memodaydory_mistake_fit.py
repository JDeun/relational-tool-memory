"""Synthetic training, ablations, and primary gate on unrelated random seeds."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_marginscreen import fold, score

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_mistake_fit as training
    import rtm_repair_memodaydory_mistake_score as scoring
    from rtm_repair_memodaydory_mistake_run import parameters


def example(n, d):
    rng = np.random.default_rng(7843)

    def matrix(width):
        v = rng.normal(size=(n, width))
        return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)

    raw = {
        k: np.column_stack((matrix(d), matrix(d), np.ones(n, dtype=np.float32)))
        for k in ("x", "z")
    }
    raw.update(
        {
            "pre": matrix(d),
            "late": matrix(d),
            "base": rng.normal(size=n).astype(np.float32),
            "norm": np.ones(n, dtype=np.float32),
        }
    )
    return raw, np.tile([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], n // 8)


class MarginScreen(unittest.TestCase):
    def test_fold_excludes_all_labels_in_held_context(self):
        raw, y = example(16, 10)
        scores, moves, checks = fold(raw, y)
        self.assertEqual(len(checks), 24)
        for k in range(4):
            held = np.arange(16) // 4 == k
            modified = y.copy()
            modified[held] = 1 - y[held]
            alternate, other, _ = fold(raw, modified)
            np.testing.assert_array_equal(scores[..., held], alternate[..., held])
            np.testing.assert_array_equal(moves[..., held], other[..., held])

    def test_move_counts(self):
        raw, y = example(16, 10)
        s, n, _ = fold(raw, y)
        result = score(raw["base"][None], y[None], {"scores": s[None], "norm": n[None]})
        np.testing.assert_array_equal(
            np.add(result["invariant"], result["conflict"]), result["hits"]
        )
        np.testing.assert_array_equal(
            16 - result["baseAdequate"][0] + np.subtract(result["down"], result["up"]),
            result["short"],
        )


@unittest.skipIf(torch is None, "requires torch")
class PairedTrial(unittest.TestCase):
    def test_fit_and_tampering(self):
        raw, y = example(64, 3072)
        raw["lengths"] = np.full(64, 41, np.int64)
        for k in ("ns", "peak", "baseline"):
            raw[k] = np.full(16, 7142, np.int64)
        training.validate(raw)
        prior = {}
        for tag in ("directX", "directZ", "rtm"):
            rank = 4 if tag == "rtm" else 1
            prior["prior_" + tag + "W"] = np.zeros((6145, rank), np.float32)
            prior["prior_" + tag + "V"] = np.zeros(
                (rank, 3072 if rank == 4 else 1), np.float32
            )
        values = training.produce(raw, y, prior)
        audit = training.audit(raw, y, prior, values)
        self.assertEqual(len(audit["maps"]), 6)
        self.assertEqual(len(parameters(values)), 14)
        values["margin_rtmW"][0, 0] += 0.1
        with self.assertRaises(ValueError):
            training.audit(raw, y, prior, values)
        raw["norm"][0] = 0
        with self.assertRaises(ValueError):
            training.validate(raw)

    def test_synthetic_pipeline_and_seal(self):
        # Test file bindings, parameter aliases and scorecard joins on a fictitious split.
        import json
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from pathlib import Path

        import rtm_regex_alert as io
        import rtm_repair_memodaydory_mistake_run as worker
        from rtm_repair_memodaydory_sentinelscore import endpoints

        rng = np.random.default_rng

        def alternate(seed):
            return rng({976901: 1191, 976902: 1192, 976903: 1193}.get(seed, seed))

        raw, _ = example(64, 3072)
        raw.update({k: np.ones(16, dtype=np.int64) for k in ("ns", "peak", "baseline")})
        raw["lengths"] = np.full(64, 38, dtype=np.int64)
        prior = {}
        for arm in ("directX", "directZ", "rtm"):
            rank = 4 if arm == "rtm" else 1
            prior[arm + "W"] = np.zeros((1, 6145, rank), np.float32)
            prior[arm + "V"] = np.zeros((1, rank, 3072 if rank == 4 else 1), np.float32)
        with (
            tempfile.TemporaryDirectory() as root,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
            patch.object(np.random, "default_rng", alternate),
        ):
            folder = Path(root)
            old = folder / "prior.npz"
            np.savez(old, **prior)
            for name in ("training-text", "questions"):
                np.savez(folder / (name + ".npz"), text=np.full((32, 3), name))
            train = io.sha(folder / "training-text.npz")
            questions = io.sha(folder / "questions.npz")
            with (
                patch.multiple(
                    training,
                    INPUT=train,
                    QUESTIONS=questions,
                    FOCUS=old,
                    FOCUS_HASH=io.sha(old),
                ),
                patch.object(worker, "QUESTIONS", questions),
            ):
                io.save(folder / "train.json", training.expected(train), raw)
                sha = io.sha(folder / "train.json")
                fit = training.prepare(folder, sha, False)
                self.assertEqual(fit, training.prepare(folder, sha, True))
                weights = fit["coefficients"]
                with np.load(folder / "weights.npz") as f:
                    self.assertEqual(len(worker.parameters(f)), 14)
                data = {
                    "scores": rng(434).normal(size=(14, 8, 4, 2)).astype(np.float32),
                    "order": worker.schedule(),
                    "lengths": np.full((8, 8), 38, np.int64),
                    **{
                        k: np.full((14, 8), 19594, np.int64)
                        for k in ("ns", "peak", "baseline")
                    },
                }
                io.save(folder / "mistake.json", worker.expected(weights), data)
                digest = io.sha(folder / "mistake.json")
                (folder / "scores.json").write_text(
                    json.dumps(scoring.report(folder, digest, False))
                )
                (folder / "check.json").write_text(
                    json.dumps(scoring.report(folder, digest, True))
                )
                arms, scores, yes, types = endpoints(folder, digest)
                self.assertEqual(len(arms), 14)
                np.testing.assert_array_equal(
                    np.array(types).sum(1), ((scores > 0) == yes).sum((1, 2, 3))
                )
                (folder / "questions.npz").write_bytes(b"different")
                with self.assertRaises(ValueError):
                    scoring.report(folder, digest, True)

    def test_score_and_cost_thresholds(self):
        generator = np.random.default_rng

        def different(seed):
            return generator({976902: 33721, 976903: 33722}[seed])

        with patch.object(np.random, "default_rng", different):
            y, *_ = scoring.targets(scoring.TEST)
            perfect = np.where(y, 1, -1).astype(np.float32)
            results = np.tile(perfect, (14, 1, 1, 1))
            results[:, 0, 0] *= -1
            results[11] = perfect
            results[4] = -perfect
            raw = {
                "scores": results,
                "order": scoring.schedule(),
                "lengths": np.ones((8, 8), np.int64),
                "peak": np.full((14, 8), 100, np.int64),
                "baseline": np.full((14, 8), 80, np.int64),
                "ns": np.tile(620 + np.arange(8, dtype=np.int64), (14, 1)),
            }
            raw["peak"][11, 0] = 105
            result = scoring.check(raw, scoring.evaluate(raw))
            self.assertTrue(result["superior"])
            self.assertEqual(result["bestDirect"], 1)
            self.assertIsNone(result["perCorrect"][4])
            for i, key in (
                (3, "betterThanPrior"),
                (7, "improved"),
                (12, "moreCorrect"),
                (13, "relation"),
            ):
                old = results[i].copy()
                results[i] = perfect
                got = scoring.check(raw, scoring.evaluate(raw))
                self.assertFalse(got[key])
                self.assertFalse(got["superior"])
                results[i] = old
            raw["peak"][11, 0] += 1
            self.assertFalse(scoring.evaluate(raw)["cost"])
            with self.assertRaises(AssertionError):
                scoring.check(
                    raw, {k: v for k, v in result.items() if k != "reproduced"}
                )
