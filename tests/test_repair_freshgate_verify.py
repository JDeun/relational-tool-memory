import unittest
from unittest.mock import patch

import rtm_repair_freshgate_verify as v


class TestRecheck(unittest.TestCase):
    def test_fresh_check(self):
        pins = {n: str(n) for n in (7132, 7135, 7137, 7138, 7139)}
        with (
            patch.dict(v.PINS, pins),
            patch.object(v.io, "load", side_effect=[1, 2, {"passed": 3}, 4, 5]) as load,
            patch.object(v, "check") as check,
            patch.object(v, "intermediates") as mid,
        ):
            m, _ = v.report()
            check.assert_called_once_with(1, 2, 4, 5, 3, True)
            mid.assert_called_once_with(1, 4, 3)
            self.assertEqual(m["run"], 7140)
            self.assertEqual(
                [c.args[1] for c in load.call_args_list], list(pins.values())
            )

    def test_corrupted_intermediates(self):
        import numpy as np
        from rtm_repair_reliant_kernel import kernel
        from test_repair_noisyaudit_check import _execute, _fixture

        data, fixed = _fixture()
        data["gram"], _ = kernel(
            data["historyExample"], data["example"], data["index"][:, :2].copy()
        )
        signs = np.array(v.old._STATES)
        fixed["labels"] = (
            signs[:4, None, :] * np.array([1, -1])[None, :, None]
        ).reshape(4, 4)
        fixed["labels"] = np.tile(fixed["labels"], (1, 16))
        fixed["signal"] = np.zeros((8, 128))
        fixed["passed"] = np.ones(2, bool)
        with (
            patch.object(v.p.old.old, "execute", _execute),
            patch.object(v, "execute", _execute),
        ):
            policy = v.p.old.choices(data, fixed, np.ones(12), True)
            v.intermediates(data, policy, fixed["passed"])
            for key in ["action", "conflict", "posterior", "historyReply", "liveReply"]:
                broken = policy[key].copy()
                broken.flat[0] = "?" if broken.dtype.kind == "U" else 9
                with self.subTest(key=key), self.assertRaises(ValueError):
                    v.intermediates(data, {**policy, key: broken}, fixed["passed"])
