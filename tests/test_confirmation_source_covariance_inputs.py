import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_inputs as inputs

score = inputs.score


class CovarianceInputs(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for obj, key, value in (
            (score, "ROOT", self.root),
            (score.train, "RAW", self.root / "training.npz"),
            (score.fit, "RAW", self.root / "fit.npz"),
            (inputs.replay.mask.transfer.cal, "DEST", self.root / "cal.json"),
        ):
            mock = patch.object(obj, key, value)
            mock.start()
            self.addCleanup(mock.stop)
        verify = patch.object(score.source.prev, "verify")
        self.verify = verify.start()
        self.addCleanup(verify.stop)
        self.scales = {
            "location": np.zeros(12),
            "spread": np.ones(12),
            "limits": np.array([5, 10]),
        }
        np.savez(score.train.RAW, run=5728, y=[0, 1, 1, 2, 2, 2], **self.scales)
        np.savez(score.fit.RAW, order=np.arange(20))
        self.digest = hashlib.sha256(score.train.RAW.read_bytes()).hexdigest()

    def test_frozen_prior_and_digest(self):
        with patch.object(score.live, "LOCK", self.digest):
            prior, order = inputs._training()
            np.testing.assert_allclose(prior, [2 / 9, 3 / 9, 4 / 9])
            np.testing.assert_array_equal(order, np.arange(20))
        with patch.object(score.live, "LOCK", "wrong"), self.assertRaises(ValueError):
            inputs._training()

    def test_synthetic_transfer_alignment_and_reader_digests(self):
        src = inputs.replay.SOURCES[2]
        n, label, _ = src
        f = score.path(n, label)
        scales = {**self.scales, "location": np.ones(12)}
        np.savez(self.root / "cal.npz", **scales)
        obs = np.ones((2, 16))
        x = score.train.scale(obs, scales["location"], scales["spread"])
        meta = {
            "run": n,
            "training": score.fit.LOCK,
            "trained": score.TRAINED,
            "fitted": score.FITTED,
            "predictions": ["q", "g"],
            "inputs": hashlib.sha256(score.pack(x)).hexdigest(),
            "calibration": inputs.replay.mask.transfer.LOCK,
        }
        f.write_text(json.dumps(meta))
        rows = {
            "ids": np.arange(2),
            "start": np.arange(2) + 90,
            "head": np.array(["a", "b"]),
        }
        np.savez(f.with_suffix(".npz"), x=x, observations=obs, **rows, **meta, **scales)
        v = {**rows, "probs": np.full((2, 2, 3, 16, 3), 1 / 3)}
        for i, name in enumerate(score.BONES):
            p = score.path(n, "infer-" + name).with_suffix(".npz")
            np.savez(p, features=np.full((2, 3, 9, 16), float(i)))
        mock_replies = [
            (v["probs"][:, i, :, :9], key) for i, key in enumerate(("q", "g"))
        ]
        with patch.object(score, "validate_reader", side_effect=mock_replies):
            a, h = inputs._part(src, v, 0, np.arange(20))
        np.testing.assert_array_equal(a, x.reshape(2, 16))
        self.assertEqual(h.shape, (2, 2, 3, 9, 16))
        np.testing.assert_array_equal(h[:, 0], 0)
        np.testing.assert_array_equal(h[:, 1], 1)
        with (
            patch.object(score, "validate_reader", return_value=(None, "wrong")),
            self.assertRaises(ValueError),
        ):
            inputs._part(src, v, 0, np.arange(20))
        with self.assertRaises(AssertionError):
            inputs._part(src, {**v, "ids": v["ids"][::-1]}, 0, np.arange(20))

    def test_flow_order(self):
        flow = {"ids": np.arange(3)}
        chunks = [
            (np.full((i, 16), float(i)), np.zeros((i, 2, 3, 9, 16))) for i in (1, 2)
        ]
        with (
            patch.object(
                inputs, "_training", return_value=(np.full(3, 1 / 3), np.arange(10))
            ),
            patch.object(inputs.replay, "load_flow", return_value=flow) as loader,
            patch.object(inputs, "_part", side_effect=chunks) as part,
        ):
            result = inputs.load("research")
            loader.assert_called_once_with(inputs.replay.SOURCES[:2])
            self.assertEqual(part.call_args_list[1].args[2], 1)
            np.testing.assert_array_equal(result["x"][:, 0], [1, 2, 2])
            self.assertEqual(result["features"].shape, (3, 2, 3, 9, 16))
            with self.assertRaises(ValueError):
                inputs.load("unknown")
