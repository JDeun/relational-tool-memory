"""Synthetic paired suffixes for the example-quantity audit."""

import unittest

import numpy as np
import rtm_repair_memolane_env as env
from rtm_repair_memolaneexample_verify import verify
from test_repair_memolane_verify import fixture


def paired():
    d, _, _ = fixture()
    amounts = np.full((2, 32, 2, 3, 2), -1, dtype=int)
    copied = np.zeros(amounts.shape[:-1], bool)
    for model, task, count in ((0, 0, 7), (0, 1, 8), (1, 0, 9), (1, 1, 0)):
        amounts[model, :count, task, 2] = (1, 2)
        copied[model, :count, task, 2] = True
    amounts[0, :, 0, 1] = (1, 2)
    copied[0, :, 0, 1] = True
    amounts[1, :5, 1, 2] = ((2, 1), (1, 1), (0, 2), (1, -1), (-1, 2))
    # Preferred is limited in the first row and unrestricted in the second.
    amounts[0, 0, 1, 1] = (13, 3)
    amounts[1, 1, 0, 1] = (13, 0)
    delta = np.zeros((2, 2, 3), dtype=int)
    delta[0, 1, 1] = 1
    delta[1, 0, 1] = -1

    def build(version):
        text = np.full(copied.shape, "invalid", dtype="U100")
        checks = np.zeros((*copied.shape, 3), bool)
        for key, quantity in np.ndenumerate(amounts[..., version]):
            if quantity == -1:
                continue
            _, i, task, _ = key
            text[key] = (
                str(quantity) + "}}}\n"
                if task
                else env.suffix(
                    d["transport"].item(i), d["preferred"].item(i), int(quantity)
                )
            )
            checks[key] = True, True, False
        checks[0, 0, 1, 1] = (True, version == 1, version == 1)
        checks[1, 1, 0, 1] = (True, True, version == 0)
        return {"suffix": text}, {"checks": checks, "summary": checks.mean(axis=1)}

    old_y, old_z = build(0)
    y, z = build(1)
    z.update(
        amounts=amounts,
        copied=copied,
        delta=delta,
        copyGate=np.array([[False, True], [True, False]]),
    )
    return d, old_y, old_z, y, z


class TestExampleReplay(unittest.TestCase):
    def test_boundaries_rejection_and_signed_changes(self):
        args = paired()
        result = verify(*args)
        for key, expected in args[-1].items():
            np.testing.assert_array_equal(result[key], expected)

    def test_independent_replay_rejects_inconsistent_pairs(self):
        d, old_y, old_z, y, z = paired()
        for field in ("amounts", "copied", "delta", "copyGate"):
            changed = z[field].copy()
            changed.flat[0] = 1 if changed.flat[0] == 0 else 0
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify(d, old_y, old_z, y, {**z, field: changed})
        with self.assertRaises(ValueError):
            verify(d, old_y, old_z, y, {**z, "delta": z["delta"].astype(float)})
        with self.assertRaises(AssertionError):
            verify(d, old_y, {**old_z, "checks": z["checks"]}, y, z)


if __name__ == "__main__":
    unittest.main()
