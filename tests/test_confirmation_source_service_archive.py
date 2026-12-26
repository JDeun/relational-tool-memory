"""Audit the archived service-transfer run independently of the model reader."""

import json
import unittest
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_service_transfer as t


class TestServiceArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = t.score.verify_pair(t.DEST)
        with np.load(t.DEST.with_suffix(".npz")) as data:
            cls.d = {k: data[k] for k in data.files}
        cls.records = t.cal.records() + t.cal.data.read(
            "transfer", t.RUNS, cls.info["metadata"]
        )

    def test_time_order(self):
        from datetime import datetime

        rows = {x["id"]: x for x in self.records}
        d = self.d
        for i, identifier in enumerate(d["ids"]):
            now = rows[identifier]
            when = now["created_at"]
            self.assertEqual(now["head_sha"], d["head"][i])
            self.assertEqual(
                int(datetime.fromisoformat(when).timestamp()), d["start"][i]
            )
            past = [rows[k] for k in d["origin"][i]]
            self.assertTrue(all(x["updated_at"] < when for x in past))
            self.assertEqual(len({x["head_sha"] for x in [now, *past]}), 5)
            self.assertTrue(all(rows[k]["created_at"] < when for k in d["requests"][i]))
        self.assertEqual(len(np.unique(d["head"])), len(d["y"]))
        self.assertFalse(self.info["stats"]["overlapTraining"])

    def test_cost_and_restore(self):
        d = self.d
        p = d["probs"]
        early, middle, delayed = np.moveaxis(p, -1, 0)
        unfinished = delayed / (middle + delayed)
        # Direct expected posterior variance reduction.
        gain = delayed * (1 - delayed) - (1 - early) * unfinished * (1 - unfinished)
        ask = gain > 0.02
        queried = np.where(
            (d["duration"] > d["limits"][0])[:, None, None, None], unfinished, 0
        )
        forecast = np.where(ask, queried, delayed)
        target = (d["duration"] > d["limits"][1])[:, None, None, None]
        loss = (forecast - target) ** 2 + 0.02 * ask
        np.testing.assert_allclose(loss, d["values"][..., 0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(ask, d["values"][..., 3])
        np.testing.assert_allclose(p[..., 0, :], p[..., 8, :], rtol=0, atol=1e-8)
        np.testing.assert_array_equal(ask[..., 0], ask[..., 8])

    def test_recent_comparator_observations_match_reader(self):
        d = self.d
        x = d["x"][:, 0, :4]
        reconstructed = np.rint(
            np.expm1(x * (3 * d["spread"][:4]) + d["location"][:4])
        )
        np.testing.assert_array_equal(reconstructed, d["observations"][:, :4])
        classes = np.searchsorted(d["limits"], reconstructed, side="left")
        np.testing.assert_array_equal(classes, d["recent"])
        expected = (np.eye(3)[classes].sum(1) + 1) / 7
        actual = d["probs"][..., t.score.ARMS.index("recent"), :]
        np.testing.assert_array_equal(
            np.broadcast_to(expected[:, None, None], actual.shape), actual
        )

    def test_transfer_does_not_reselect(self):
        d = self.d
        original = json.loads(Path(t.policy.FIT).read_text())["choices"]
        transferred = self.info["trust"]["choices"]
        self.assertEqual(transferred, {**original, "ageCut": 85.0})
        self.assertIn("knn64", self.info["trust"]["required"])
        histories = d["observations"]
        use = (histories[:, 4] <= 85) & (histories[:, 12] * histories[:, 13] >= 0)
        np.testing.assert_array_equal(d["trust_use"], use)
        expected = np.where(
            use[:, None, None, None, None],
            d["probs"],
            d["fallback"][:, None, :, None, :],
        )
        np.testing.assert_array_equal(d["trust_gated"], expected)
        self.assertEqual(
            self.info["trust"]["groupCounts"], [int(use.sum()), int((~use).sum())]
        )
