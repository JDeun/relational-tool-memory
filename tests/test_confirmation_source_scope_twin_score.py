import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_scope_twin_score as result


class TestPublicationBarrier(unittest.TestCase):
    def test_lock_before_target(self):
        with (
            patch.object(result, "FORECAST", "0" * 64),
            patch.object(result.run.tools, "Provider") as provider,
        ):
            with self.assertRaisesRegex(ValueError, "Unrecognized prior"):
                result.report(True)
            provider.assert_not_called()

    def test_arm_order_before_target(self):
        with (
            patch.object(result.metrics, "ARMS", result.metrics.ARMS[::-1]),
            patch.object(result.run.tools, "Provider") as provider,
        ):
            with self.assertRaisesRegex(ValueError, "Unregistered forecast arms"):
                result.report(True)
            provider.assert_not_called()

    def test_cannot_reacquire_to_forecast_path(self):
        with (
            patch.object(result, "DEST", result.run.DEST),
            patch.object(result.run.tools, "Provider") as provider,
        ):
            with self.assertRaises(FileExistsError):
                result.acquire()
            provider.assert_not_called()
