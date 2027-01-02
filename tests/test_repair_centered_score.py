"""Synthetic tests of fresh edge alignment and held action grading."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_centered_score as grade


class CenteredScore(unittest.TestCase):
    def setUp(self):
        ticket = np.broadcast_to(np.arange(720) % 48, (2, 16, 720)).copy()
        times = np.broadcast_to(np.arange(48), (2, 2, 16, 48)).copy()
        times[1] += 48
        times[0, 1, 15] += 96
        clean = np.zeros((2, 16, 720, 2), dtype=int)
        clean[..., 1] = 1
        clean[..., 48:96, :] = [1, 0]
        clean[..., 96:144, :] = [0, 0]
        self.stream = {"ticket": ticket, "clean": clean, "time": times}
        self.law = {
            "mass": np.array([[0.5, 0.5], [0.75, 0.25]]),
            "delta": np.array([[0.2, -0.2], [0.15, -0.15]]),
        }
        self.topic = np.arange(48) % 2
        self.margin = np.zeros((2, 15, 48, 2, 2, 16))

    def test_topic_time_alignment_and_population_specific_laws(self):
        edge = grade.targets(self.stream, self.law, self.topic)
        self.assertEqual(edge.shape, grade.SHAPE)
        np.testing.assert_allclose(edge[:, 0, 0], 0.4)
        np.testing.assert_allclose(edge[:, 1, 0], -0.4)
        np.testing.assert_allclose(edge[0, 0, 1], 0.2)
        np.testing.assert_allclose(edge[1, 0, 1, :-1], 0.6)
        self.assertAlmostEqual(edge[1, 0, 1, -1], -0.2)
        np.testing.assert_allclose(edge[0, 1, 1], -0.6)
        np.testing.assert_allclose(edge[1, 1, 1], -0.2)

    def test_no_negative_ids_or_mismatched_time_indices(self):
        self.stream["clean"][0, 0, 0, 1] = -1
        with self.assertRaises(ValueError):
            grade.targets(self.stream, self.law, self.topic)
        self.stream["clean"][0, 0, 0, 1] = 1
        self.stream["time"][0, 1, 3, 4] = 5
        with self.assertRaises(AssertionError):
            grade.targets(self.stream, self.law, self.topic)

    def test_only_frozen_actions_graded_and_ties_split(self):
        pins = {n: str(n) for n in grade.SOURCES}
        self.margin[0, [0, 10], :, 0, 0, 0] = -9
        self.margin[1, 4, :24, 1, 0] = 7
        bank = {"history": np.zeros((2, *grade.SHAPE, 2, 2))}
        records = [
            {},
            {"margin": self.margin[0]},
            {"margin": self.margin[1]},
            bank,
            self.stream,
            self.law,
            {"topic": self.topic},
        ]
        with (
            patch.object(grade, "PINS", pins),
            patch.object(grade.io, "load", side_effect=records) as load,
        ):
            meta, out = grade.report()
        self.assertEqual(
            load.call_args_list[0], call(grade.src.file(6802, "verify"), "6802")
        )
        self.assertEqual(meta["freeze"], ["6800", "6801"])
        self.assertIn("6441", meta["sources"])
        self.assertIn("6596", meta["sources"])
        self.assertEqual(out["rate"].shape, (2, 15, 2, 2))
        self.assertAlmostEqual(out["path"][0, 0, 0, 0, 0], 0.61375 - 0.21375 * 0.4)
        self.assertAlmostEqual(out["rate"][0, 0, 0, 0], 0.61375 - 0.21375 * 0.4 / 16)
        self.assertAlmostEqual(out["rate"][1, 4, 1, 0], 0.61375 - 0.21375 * 0.2)
        np.testing.assert_array_equal(out["sign"], np.sign(self.margin))

    def test_reversed_restoration_rejected(self):
        self.margin[0, 10, 0] = -1
        with self.assertRaises(AssertionError):
            grade.score(self.margin, np.ones(grade.SHAPE))
        with self.assertRaises(ValueError):
            grade.score(self.margin, np.full(grade.SHAPE, np.nan))
