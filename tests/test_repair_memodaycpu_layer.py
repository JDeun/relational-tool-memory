"""Toy notices for the sparse CPU readout and its training-time dual."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycpu_layer as cpu
from rtm_repair_memodayboth_lex import features, margins

A = "Requested Region keeps the order. Other Region uses stock. Delivery?"
B = "Other Region waits. Requested Region uses stock! What time?"
C = "다른 지역은 대기. 대상 지역은 출발! 며칠 걸리나요?"
D = "대상 지역은 대기. 다른 지역은 출발! 언제 오나요?"
E = "Other Region waits. Requested Region keeps the unusual order. Where?"
F = "대상 지역은 곧 출발. 다른 지역은 영업 중. 언제인가요?"


class TestCPULayer(unittest.TestCase):
    def test_dual_equivalence(self):
        train = [A, B, C, D, D, A, A]
        labels = [1, -1, 1, -1, -1, 1, 1]
        test = [D, E, F, C, B, F, A]
        head = cpu.fit(train, labels)
        actual = cpu.predict(head, iter(test))
        self.assertEqual(actual.shape, (len(test),))
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_allclose(
            actual, margins(train, labels, test), atol=1e-12, rtol=0
        )
        self.assertIs(type(head[0]), dict)
        self.assertIs(type(head[1]), float)
        self.assertTrue(
            all(isinstance(k, str) and type(v) is float for k, v in head[0].items())
        )
        self.assertTrue(set(head[0]) <= set().union(*(features(t) for t in train)))

    def test_repeated_training_rows_and_intercept(self):
        head = cpu.fit([A, A, A], [1, -1, 1])
        np.testing.assert_allclose(
            cpu.predict(head, [A, E, D]), np.full(3, 1 / 3), atol=1e-12, rtol=0
        )
        self.assertEqual(cpu.fit([A, B], [4, 4]), ({}, 4.0))
        self.assertEqual(cpu.predict(head, []).shape, (0,))

    def test_no_cache_or_batch_effects(self):
        head = cpu.fit([A, B, C, D], [1, -1, 1, -1])
        original = (head[0].copy(), head[1])
        with patch.object(cpu, "features", wraps=features) as inspect:
            batch = cpu.predict(head, [A, A, E, B])
            self.assertEqual(inspect.call_count, 4)
        result = np.concatenate(
            [cpu.predict(head, [s + "\nNoisy cue."]) for s in (A, A, E, B)]
        )
        np.testing.assert_array_equal(result, batch)
        self.assertEqual(head, original)

    def test_invalid_labels_and_missing_destination(self):
        for train, labels in (([], []), ([A], []), ([A], [[1]]), ([A], [np.inf])):
            with self.assertRaises(ValueError):
                cpu.fit(train, labels)
        with self.assertRaises(ValueError):
            cpu.predict(({}, 0), ["No regions. No destination. When?"])
