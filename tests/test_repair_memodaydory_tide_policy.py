"""Tiny invented records and a narrow artificial Dory; no validation episodes."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_tide_calls as calls
from test_repair_memodaydory_tide_bayes import check, toy

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tide_fit as fit
    import rtm_repair_memodaydory_tide_native as native
    import rtm_repair_memodaydory_tide_policy as policy
    import rtm_repair_memodaydory_tide_worker as worker
    import test_repair_memodaydory_tide_native as small


class Staging(unittest.TestCase):
    def test_no_hidden_setting(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("rtm_repair_memodaydory_tide_device.target") as held,
        ):
            for stage in ("train", "probes", "targets", "reserve"):
                with self.assertRaises(ValueError):
                    calls.collect(Path(tmp), stage)
            held.assert_not_called()

    def test_views(self):
        names = ("internal", "folded", "direct", "fixed", "zero", "mixture", "flat")
        choices = {s: dict.fromkeys(names, "1020") for s in ("992101", "992102")}
        self.assertEqual(calls.visits(choices, 2), [{"0", "1"}, {"0", "2"}])
        choices["992101"]["direct"] = "1123"
        with self.assertRaises(ValueError):
            calls.visits(choices, 2)


@unittest.skipIf(torch is None, "requires torch")
class Policy(unittest.TestCase):
    def test_features(self):
        row = toy()
        self.assertEqual(fit.basis(row), (3, 0))
        self.assertEqual(fit.prior_bit(row), 1)
        self.assertEqual(len(fit.encode(row)), 22)
        with self.assertRaises(ValueError):
            fit.encode(row, 3)
        self.assertEqual(fit.prompt_index(24).tolist(), [0, 1] * 12 + [2, 3] * 12)
        # Changing another fork must not affect the selected feature.
        probes = {"1": check(1, 1)}

        def fn(_, k):
            return probes[k]

        a = fit.next_features([row], "11", fn)
        self.assertTrue(
            torch.equal(a, fit.next_features([row], "11", fn, revision="restored"))
        )
        self.assertFalse(
            torch.equal(a, fit.next_features([row], "11", fn, revision="edited"))
        )
        self.assertTrue(
            torch.equal(
                fit.base_features([row])[0],
                fit.next_features([row], "11", fn, revision="withdrawn"),
            )
        )

    def test_tiny_policy(self):
        fixture = small.TideNative()
        fixture.setUp()
        rows = [toy() for _ in range(12)]
        branches = [[check(u, int(u == 1)) for u in row["options"]] for row in rows]
        data = native.prepare(
            fixture.net, fixture.x, native.fit(fixture.net, fixture.train)
        )
        models = {}
        for name in ("internal", "direct"):
            net = fit.train(
                data, rows, branches, [1] * 12, 992101, direct=name == "direct", steps=2
            )
            models[name] = policy.restore_model(
                policy.store_model(net, "a"), "a", name == "direct"
            )
        choices, risk = policy.choose(rows, data, models)
        self.assertEqual(choices["zero"], "0" * 24)
        np.testing.assert_allclose(
            risk["risk_internal"], risk["risk_folded"], atol=1e-10
        )

        def lookup(i, k):
            self.assertTrue(any(k in d[2 * i : 2 * i + 2] for d in choices.values()))
            return branches[i][int(k)]

        pred, detail = policy.forecast(rows, data, models, choices, lookup)
        self.assertEqual(pred["internal"], pred["restored"])
        self.assertEqual(pred["withdrawn"], pred["before"])
        self.assertEqual(
            detail["internal_change"].tobytes(), detail["restored_change"].tobytes()
        )
        np.testing.assert_allclose(detail["internal"], detail["folded"], atol=1e-10)

    def test_disclosure(self):
        self.assertEqual(
            policy.disclose(np.array([0.0, 0.25, 0.5, 0.75, 1.0])),
            {"bits": "00011", "defer": "01110"},
        )
        with self.assertRaises(ArithmeticError):
            policy.disclose(np.array([np.nan]))

    def test_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data = {"a": np.array(3.0)}
            with patch("builtins.print"):
                worker.save(path, "sample", path, [], data)
            keys = ["sample.json", "sample.npz"]
            (path / "sample.sha256").write_text(
                "".join(worker.io.sha(path / f) + "  " + f + "\n" for f in keys)
            )
            self.assertEqual(worker.checked(path, path, "sample")["a"].item(), 3.0)
            (path / "sample.npz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                worker.checked(path, path, "sample")
