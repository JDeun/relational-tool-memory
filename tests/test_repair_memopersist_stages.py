"""Exercise all confirmation interfaces without any captured model outputs."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memopersist_policy as p
import rtm_repair_memopersist_score as s
import rtm_repair_memopersist_verify as v
from test_repair_memoparallel_policy import _trace
from test_repair_memorevise_verify import _inputs


def _example():
    panel, _ = _inputs()
    trust, mass = p.base.src.rotate()
    training = {
        "trainKey": panel["trainKey"].copy(),
        "trainTrust": trust,
        "trainMass": mass,
        "profiles": p.base.src.TRUST.copy(),
    }
    data = {**panel, **training}
    raw, frozen = [_trace(), _trace()], []
    for index, trace in enumerate(raw):
        trace["internal_raw"] = np.array(float(index))
        frozen.append(
            {
                "params": trace["params"].copy(),
                "internal_raw": trace["internal_raw"].copy(),
                "loss": trace.pop("loss"),
                "trainError": trace.pop("trainError"),
            }
        )
    raw[1]["control"][2, 1, :7, 3] = 1
    return data, raw, training, frozen


class TestPersistence(unittest.TestCase):
    def test_reports_on_new_predictions_only(self):
        d, raw, train, prior = _example()
        pins = {
            n: str(n) for n in (7918, 7919, 7920, 7921, 7930, 7931, 7932, 7933, 7934)
        }
        pins[7933] = s.LOCK
        models = ("qwen", "gemma")
        captures = {
            p.base.src.DEST: (7918, train),
            p.base.src.file(7919, models[0]): (7919, prior[0]),
            p.base.src.file(7920, models[1]): (7920, prior[1]),
            p.base.DEST: (7921, {"coef": p.base.controls(d)[0]}),
            (7930, "data"): (7930, d),
            (7931, models[0]): (7931, raw[0]),
            (7932, models[1]): (7932, raw[1]),
        }

        def load(path, pin):
            run, data = captures[path]
            self.assertEqual(pin, pins[run])
            return data

        src = SimpleNamespace(
            PINS=pins,
            io=SimpleNamespace(load=load, save=Mock()),
            MODELS=models,
            file=lambda n, label: (n, label),
            DEST=(7930, "data"),
            REG="synthetic",
        )
        with patch.dict(sys.modules, {"rtm_repair_memopersist_data": src}):
            meta, z = p.report()
            self.assertEqual(meta["run"], 7933)
            self.assertIn(pins[7921], meta["sources"])
            self.assertNotIn("loss", raw[0])
            captures[7933, "policy"] = (7933, z)
            meta, y = s.report()
            self.assertEqual(meta["run"], 7934)
            self.assertEqual(meta["freeze"], s.LOCK)
            self.assertEqual(y["groups"].shape, (2, 16, 5, 10))
            self.assertEqual(y["directPass"].shape, (2,))
            np.testing.assert_array_equal(y["preserved"], [True, False])
            captures[7934, "score"] = (7934, y)
            meta, result = v.report(save=True)
            self.assertEqual(meta["run"], 7935)
            np.testing.assert_allclose(result["groups"], y["groups"], atol=1e-12)
            src.io.save.assert_called_once_with((7935, "verify"), meta, result)
            pins[7933] = "changed"
            with self.assertRaisesRegex(ValueError, "Changed confirmation predictions"):
                s.report()

    def test_changed_training_or_weights(self):
        d, raw, train, prior = _example()
        for key in train:
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                p.policy(d, raw, {**train, key: train[key] + 1}, prior)
        raw[0]["internal_raw"] += 1
        with self.assertRaisesRegex(AssertionError, "internal_raw"):
            p.policy(d, raw, train, prior)
        del raw[0]["internal_raw"]
        with self.assertRaisesRegex(ValueError, "Changed reader state fields"):
            p.policy(d, raw, train, prior)
        raw[0]["trainTime"] = np.array([1.0])
        with self.assertRaisesRegex(ValueError, "Unexpected training"):
            p.policy(d, raw, train, prior)

    def test_unchanged_ridge_and_historical_diagnostics(self):
        d, raw, train, prior = _example()
        with self.assertRaisesRegex(AssertionError, "coef"):
            p.policy(d, raw, train, prior, {"coef": np.full(171, 100.0)})
        prior[1]["trainError"] = np.array([0.004])
        with self.assertRaisesRegex(ValueError, "Replay discrepancy"):
            p.policy(d, raw, train, prior)

    def test_use_exact_stored_coefficients_after_roundoff(self):
        d, raw, train, prior = _example()
        pinned = p.base.controls(d)[0].copy()
        pinned[0] += 1e-13
        z = p.policy(d, raw, train, prior, {"coef": pinned})
        np.testing.assert_array_equal(z["coef"], pinned)
        with self.assertRaises(ValueError):
            p.policy(d, raw, train, prior, {"coef": pinned[:1]})
