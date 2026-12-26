"""R7204–7224. Exercise all report boundaries with a single synthetic CPU capture."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import rtm_repair_gainpair_policy as gainpair_policy
import rtm_repair_gainpair_score as gainpair_score
import rtm_repair_gainpair_verify as gainpair_verify
import rtm_repair_pricecal_policy as pricecal_policy
import rtm_repair_pricecal_score as pricecal_score
import rtm_repair_pricecal_verify as pricecal_verify
import rtm_repair_repeatlate_data as src
import rtm_repair_repeatlate_policy as late
import rtm_repair_repeatlate_score as late_score
import rtm_repair_repeatlate_verify as late_verify
import rtm_repair_repeatstop_policy as stop
import rtm_repair_repeatstop_score as stop_score
import rtm_repair_repeatstop_verify as stop_verify
import rtm_repair_repeattrust_policy as trust
import rtm_repair_repeattrust_score as trust_score
import rtm_repair_repeattrust_verify as trust_verify
import rtm_repair_twinrisk_policy as twinrisk_policy
import rtm_repair_twinrisk_score as twinrisk_score
import rtm_repair_twinrisk_verify as twinrisk_verify
import rtm_repair_useagain_policy as useagain_policy
import rtm_repair_useagain_score as useagain_score
import rtm_repair_useagain_verify as useagain_verify
from rtm_repair_orientfit_check import features
from rtm_repair_repeatlate_run import capture
from test_repair_reliant_run import Net, tok


def _panel():
    data = src.challenge(
        {
            "beta": np.linspace(-0.4, 0.7, 20),
            "general": np.arange(24),
            "example": np.array(["old"]),
            "historyExample": np.array(["older"]),
        }
    )
    inputs = data | {
        "route": data["index"][:, :2].copy(),
        "variant": data["historyIndex"][:, 3].copy(),
    }
    with redirect_stdout(StringIO()):
        raw = capture(Net(), tok, [1, 2], inputs, "cpu")
    raw.update(
        ordinaryError=np.zeros(24),
        ordinaryFirst=np.arange(24),
        ordinaryLast=np.arange(24),
    )
    return data, raw


class RepeatLatePipeline(unittest.TestCase):
    def test_reports_and_swapped_prediction(self):
        data, raw = _panel()
        alpha = np.linspace(-0.3, 0.55, 12)
        calibration = trust.old.cal
        signs = np.tile(
            trust.old.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        rates = calibration.event_rates(signs)
        _, estimate, _ = calibration.infer(rates[:, 0])
        mass = calibration.binomial(rates)
        files = {
            trust.old.orientation.fit.DEST: (7126, {"alpha": alpha}),
            trust.old.cal.DEST: (7159, {"estimate": estimate, "matches": signs}),
            trust.old.cal.file(7160, "score"): (7160, {"mass": mass}),
            src.DEST: (7201, data),
        }
        for run, name in enumerate(src.MODELS, 7202):
            files[src.file(run, name)] = (run, raw)
        pins = {n: f"synthetic-{n}" for n in (7126, 7159, 7160, *range(7201, 7225))}
        loaded = []

        def load(path, pin):
            run, arrays = files[path]
            self.assertEqual(pin, pins[run])
            loaded.append(pin)
            return arrays

        reports = (
            late,
            late_score,
            late_verify,
            trust,
            trust_score,
            trust_verify,
            stop,
            stop_score,
            stop_verify,
            gainpair_policy,
            gainpair_score,
            gainpair_verify,
            useagain_policy,
            useagain_score,
            useagain_verify,
            pricecal_policy,
            pricecal_score,
            pricecal_verify,
            twinrisk_policy,
            twinrisk_score,
            twinrisk_verify,
        )
        with (
            patch.dict(src.PINS, pins, clear=True),
            patch.object(src.io, "load", load),
            patch.object(late_score, "LOCK", pins[7204]),
            patch.object(trust_score, "LOCK", pins[7207]),
            patch.object(stop_score, "LOCK", pins[7210]),
            patch.object(gainpair_score, "LOCK", pins[7213]),
            patch.object(useagain_score, "LOCK", pins[7216]),
            patch.object(pricecal_score, "LOCK", pins[7219]),
            patch.object(twinrisk_score, "LOCK", pins[7222]),
        ):
            result = {}
            for n, report in enumerate(reports, 7204):
                loaded.clear()
                meta, arrays = report.report()
                self.assertEqual(meta["run"], n)
                self.assertEqual(
                    meta["registration"],
                    src.REG
                    if n < 7213
                    else gainpair_policy.REG
                    if n < 7219
                    else pricecal_policy.REG
                    if n < 7222
                    else twinrisk_policy.REG,
                )
                self.assertCountEqual(meta["sources"], set(loaded))
                if n % 3 == 2:
                    self.assertEqual(meta["freeze"], pins[n - 1])
                self.assertNotIn(report.DEST, files)
                files[report.DEST] = (n, arrays)
                result[n] = arrays

            np.testing.assert_array_equal(result[7206]["passed"], [True, True])
            np.testing.assert_array_equal(result[7209]["passed"], [True, True])
            np.testing.assert_array_equal(
                result[7204]["bank"][0], result[7204]["bank"][1]
            )
            signed = np.array([1, 1, -1, -1])[:, None] * (
                features(data["gram"]) @ alpha
            )
            np.testing.assert_allclose(
                result[7207]["q"], 1 / (1 + np.exp(-signed)), atol=1e-13, rtol=0
            )
            self.assertEqual(result[7205]["mean"].shape, (2, 118))
            self.assertEqual(result[7208]["mean"].shape, (5, 5, 2, 7, 68))
            self.assertEqual(result[7211]["mean"].shape, (5, 5, 2, 3, 68))
            np.testing.assert_allclose(
                result[7211]["usage"].sum(-1), 1, atol=1e-13, rtol=0
            )
            for n in (7206, 7209, 7212, 7215, 7218, 7221, 7224):
                np.testing.assert_array_equal(result[n]["both"], result[n - 1]["both"])

            # Preserve the vote histogram but change the ticket assignments.
            changed = result[7204]["choice"].copy()
            row = np.ptp(changed[0], axis=-1).argmax()
            a, b = changed[0, row].argmin(), changed[0, row].argmax()
            self.assertNotEqual(a, b)
            changed[0, row, [a, b]] = changed[0, row, [b, a]]
            with (
                patch.dict(result[7204], {"choice": changed}),
                self.assertRaisesRegex(ValueError, "Different votes"),
            ):
                late_verify.report()
