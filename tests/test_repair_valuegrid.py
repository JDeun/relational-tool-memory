"""R7231–7233. Run all report interfaces with in-memory synthetic inputs."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_valuegrid_policy as p
import rtm_repair_valuegrid_score as score
import rtm_repair_valuegrid_verify as verify
from rtm_repair_valuelate_run import capture
from test_repair_reliant_run import Net, tok


def _inputs(*, perturb=True):
    data = p.src.challenge(
        {
            "beta": np.linspace(-0.5, 0.7, 20),
            "general": np.arange(24),
            "example": np.array(["previous"]),
            "historyExample": np.array(["older"]),
        }
    )
    received = data | {
        "route": data["index"][:, :2].copy(),
        "variant": data["historyIndex"][:, 3].copy(),
    }
    with redirect_stdout(StringIO()):
        raw = capture(Net(), tok, [1, 2], received, "cpu")
    raw.update(
        ordinaryError=np.zeros(24),
        ordinaryFirst=np.arange(24),
        ordinaryLast=np.arange(24),
    )
    if perturb:
        raw["logits"][0, :, 0, 0] += np.linspace(-1, 1, 128)
    fixed = p.panel.panel_results(data, [raw, raw])
    signs = np.tile(
        p.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
        (1, 1, 1, 16),
    )
    rates = p.old.cal.event_rates(signs)
    _, estimate, _ = p.old.cal.infer(rates[:, 0])
    return (
        data,
        raw,
        fixed,
        np.linspace(-0.3, 0.6, 12),
        estimate,
        p.old.cal.binomial(rates),
    )


class ValueGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, raw, fixed, alpha, estimate, mass = _inputs()
        cls.passed = np.array([True, False])
        cls.data, cls.raw, cls.fixed = data, raw, fixed
        cls.alpha, cls.estimate, cls.mass = alpha, estimate, mass
        cls.policy = p.decide(data, fixed, (raw, raw), alpha, estimate)
        cls.result = score.evaluate(data["index"], fixed, cls.policy, mass, cls.passed)

    def test_reports_and_physical_provenance(self):
        files = {
            p.old.orientation.fit.DEST: (7126, {"alpha": self.alpha}),
            p.old.cal.DEST: (7159, {"estimate": self.estimate}),
            p.old.cal.file(7160, "score"): (7160, {"mass": self.mass}),
            p.src.DEST: (7225, self.data),
            p.panel.DEST: (7228, self.fixed),
            p.src.file(7230, "verify"): (7230, {"passed": self.passed}),
        }
        for n, name in enumerate(p.src.MODELS, 7226):
            files[p.src.file(n, name)] = (n, self.raw)
        pins = {n: f"synthetic-{n}" for n in (7126, 7159, 7160, *range(7225, 7234))}
        loaded = set()

        def load(path, pin):
            n, value = files[path]
            self.assertEqual(pin, pins[n])
            loaded.add(pin)
            return value

        with (
            patch.dict(p.PINS, pins, clear=True),
            patch.object(p.io, "load", load),
            patch.object(score, "LOCK", pins[7231]),
        ):
            for n, module in enumerate((p, score, verify), 7231):
                loaded.clear()
                meta, result = module.report()
                self.assertEqual(meta["run"], n)
                self.assertEqual(meta["registration"], p.panel.REG)
                self.assertCountEqual(meta["sources"], loaded)
                self.assertNotIn(module.DEST, files)
                files[module.DEST] = (n, result)
            with patch.object(score, "LOCK", "changed"), self.assertRaises(ValueError):
                score.report()
        np.testing.assert_array_equal(result["passed"], self.passed)
        self.assertFalse(result["accepted"][:, 1].any())
        self.assertFalse(result["both"])
        np.testing.assert_array_equal(result["stopAccept"], self.result["stopAccept"])

    def test_clean_full_select_and_fixed_gain(self):
        r = self.result
        self.assertEqual(self.policy["grid"].shape, (2, 4, 81, 128))
        self.assertEqual(r["mean"].shape, (3, 2, 149))
        self.assertEqual(r["delta"].shape, (9, 3, 2))
        self.assertEqual(r["accepted"].shape, (3, 2))
        self.assertEqual(r["stopUsage"].shape, (5, 5, 3, 3))
        np.testing.assert_array_equal(r["fixed"], r["mean"][..., 97])
        np.testing.assert_array_equal(r["fixedDelta"], r["mean"][..., 46] - r["fixed"])
        np.testing.assert_allclose(
            r["mean"][1, :, :68], r["fullMean"][0, :, :, 6].mean(0), atol=1e-12
        )
        np.testing.assert_allclose(
            r["mean"][2, :, :68], r["stopMean"][0, :, :, 1].mean(0), atol=1e-12
        )
        np.testing.assert_allclose(
            r["stopBudget"], r["stopUsage"][0].mean(0) @ [0, 1, 2]
        )

    def test_policy_cannot_use_ticket_labels_or_edited_logits(self):
        data = self.data | {"index": self.data["index"].copy()}
        data["index"][:, 2] ^= 1
        raw = self.raw | {"logits": self.raw["logits"].copy()}
        raw["logits"][1:] += 17.0
        changed = p.decide(data, self.fixed, (raw, raw), self.alpha, self.estimate)
        for key in self.policy:
            np.testing.assert_array_equal(changed[key], self.policy[key])

    def test_reject_modified_evidence_or_scores(self):
        args = (
            self.data,
            self.fixed,
            (self.raw, self.raw),
            self.alpha,
            self.estimate,
            self.mass,
            self.passed,
        )
        for field in (
            "matches",
            "state",
            "stopState",
            "calls",
            "grid",
            "fullMean",
            "stopBudget",
            "fixed",
        ):
            policy, result = self.policy.copy(), self.result.copy()
            target = policy if field in policy else result
            values = target[field].copy()
            values.flat[0] += 1
            target[field] = values
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify.audit(*args, policy, result)
