"""Synthetic plan and event archives with independently constructed branch costs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_noisy_archive as a


class NoisyArchive(unittest.TestCase):
    def setUp(self):
        self.names = np.array([[f"tool{i}_{j}" for j in range(12)] for i in range(3)])
        self.files = {}
        self.prob = np.empty((3, 2, 2, 2, 48))
        self.mask = np.zeros_like(self.prob, dtype=bool)
        self.truth = np.zeros((3, 2, 2, 48), dtype=np.uint8)
        self.expected = np.empty((3, 2, 2, 2))
        for i, width in enumerate((24, 37, 5)):
            # Distinguish both models, both methods and all three suites.
            p = np.full((2, width, 2, 48), 0.5)
            selected = np.zeros_like(p, dtype=bool)
            for model, arm in np.ndindex(2, 2):
                k = ((8 if i == 0 else 1), 0)[arm]
                n = 1 + i * 4 + model * 2 + arm
                p[model, k, 0, :n] = np.linspace(0.9, 0.99, n)
                p[model, k, 1] = 1 - p[model, k, 0]
                selected[model, k, :, :n] = True
                self.prob[i, model, arm] = p[model, k]
                self.mask[i, model, arm] = selected[model, k]
            mask = np.stack((selected, np.zeros_like(selected)), axis=int(i != 0))
            self.files[a._PLANS[i]] = {"prob": p, "mask": selected if i == 0 else mask}

            y = self.truth[i]
            for d, f in np.ndindex(2, 2):
                y[d, f] = (np.arange(48) + i + d + f) % 2
            targets = np.array(
                [
                    (
                        d,
                        f,
                        item,
                        self.names[i, item // 4],
                        "tag",
                        1,
                        "class",
                        "raw",
                        "clean",
                        y[d, f, item],
                    )
                    for d, f, item in np.ndindex(y.shape)
                ],
                dtype=str,
            )
            replies = np.where(mask[..., None, :], np.arange(2)[:, None], 2)
            costs = np.zeros((2, 2, 2, width))
            for model, arm, d, f in np.ndindex(2, 2, 2, 2):
                k = ((8 if i == 0 else 1), 0)[arm]
                prob = p[model, k, d]
                pre = 0.25 + 0.5 * prob
                post = np.where(selected[model, k, d], 1 - prob if f else prob, pre)
                fee = 0.04 * selected[model, k, d]
                axes = (model, 0) if i else (0, model)
                costs[:, *axes, k] += (0.125 if f else 0.375) * np.array(
                    [
                        ((pre - y[d, f]) ** 2).mean(),
                        (((post - y[d, f]) ** 2) + fee).mean(),
                    ]
                )
                self.expected[i, model, arm] = costs[:, *axes, k]
            keys = ("preRisk", "postRisk") if i == 1 else ("before", "post")
            self.files[a._SCORES[i]] = {
                "reply": replies.reshape(-1, 2, 2, 48).astype(np.uint8),
                "truth": y.copy(),
                "targets": targets,
                keys[0]: costs[0],
                keys[1]: costs[1],
            }
        self.load = self.enterContext(
            patch.object(a.io, "load", side_effect=lambda *key: self.files[key])
        )
        self.enterContext(patch.object(a, "_names", return_value=self.names))

    def test_prediction_path_never_reads_scores(self):
        v = a.predictions()
        self.assertEqual([c.args for c in self.load.call_args_list], list(a._PLANS))
        self.assertEqual(set(v), {"prob", "mask"})
        np.testing.assert_array_equal(v["prob"], self.prob)
        np.testing.assert_array_equal(v["mask"], self.mask)

    def test_costs_and_event_axes(self):
        v = a.observations()
        self.assertEqual(set(v), {"truth", "reply", "names", "before", "post"})
        np.testing.assert_array_equal(v["names"], self.names)
        np.testing.assert_array_equal(v["truth"], self.truth)
        np.testing.assert_array_equal(
            v["reply"], np.where(self.mask[..., None, :], np.arange(2)[:, None], 2)
        )
        for j, key in enumerate(("before", "post")):
            np.testing.assert_allclose(
                v[key], self.expected[..., j], rtol=0, atol=1e-15
            )

    def test_reject_changes_to_masks_responses_tools_and_scores(self):
        for key, field, index, value in (
            (a._PLANS[1], "mask", (1, 0, 0, 1, 0), False),
            (a._PLANS[0], "prob", (0, 8, 0, 3), np.nan),
            (a._SCORES[2], "reply", (0, 1, 1, 47), 0),
            (a._SCORES[0], "reply", (8, 0, 0, 0), 1),
            (a._SCORES[1], "truth", (0, 0, 0), 0),
            (a._SCORES[2], "targets", (1, 3), "another"),
            (a._SCORES[0], "post", (0, 1, 8), 0.4),
            (a._SCORES[1], "preRisk", (0, 0, 0), np.nan),
        ):
            with self.subTest(field=field, index=index):
                x = self.files[key][field]
                old = x[index]
                x[index] = value
                with self.assertRaises(ValueError):
                    a.observations()
                x[index] = old
        self.names[1, 2] = self.names[0, 0]
        with self.assertRaises(ValueError):
            a.observations()
