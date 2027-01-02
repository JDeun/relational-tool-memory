"""Exercise both inspection budgets on the same synthetic memory."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_deferkeep_verify as one
import rtm_repair_reprobe_verify as two
from rtm_repair_reliant_kernel import kernel
from test_repair_noisyaudit_check import _execute, _fixture


class TwoBudgets(unittest.TestCase):
    def test_inspection_invariance_and_permutation(self):
        rng = np.random.default_rng(7152)
        data, frozen = _fixture()
        data["gram"], _ = kernel(
            data["historyExample"], data["example"], data["index"][:, :2]
        )
        signs = two.p.H
        frozen["labels"] = np.tile(
            (signs[:, None, :] * np.array([1, -1])[None, :, None]).reshape(4, 4),
            (1, 16),
        )
        frozen["signal"] = rng.normal(size=(8, 128))
        ok = frozen["passed"] = np.ones(2, bool)
        with patch.object(one.p.first.old.old, "execute", _execute):
            past = one.p.first.old.choices(
                data, frozen, rng.normal(size=12), fresh=True
            )
        fixed = dict(frozen)
        fixed["values"] = rng.normal(size=(2, 55, 128))
        fixed["choice"] = np.sign(fixed["values"]).astype(np.int8)
        for key in ("residual", "late"):
            fixed[key] = rng.integers(-1, 2, (2, 8, 128), dtype=np.int8)
        idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        single = one.p.commit(past)
        a = one.p.choices(fixed, single, idx[:, :2])
        alt = one.reconstruct(past, fixed, idx)
        np.testing.assert_array_equal(single, alt[0])
        np.testing.assert_array_equal(a, alt[1])
        second, dual = two.p.histories(data, past)
        b = two.p.choices(fixed, dual, idx[:, :2])
        expected = two.reconstruct(past, fixed, idx)
        two.validate(
            {"second": second, "state": dual, "decision": b},
            expected,
            {"state": single, "decision": a},
        )
        r = one.score.evaluate(a, single, idx, past["mix"], past["noise"], ok)
        z = two.score.evaluate(b, dual, second, idx, past["mix"], ok)
        for key in ("mean", "quality"):
            for j in range(5):
                np.testing.assert_array_equal(
                    z[key][:, j, ..., 1, :], r[key][:, 2, ..., 8, :]
                )

        # Reordering the new panel may move requests, never the persisted state.
        perm = rng.permutation(128)
        moved = {k: v[..., perm] if v.shape[-1] == 128 else v for k, v in fixed.items()}
        np.testing.assert_array_equal(
            two.p.choices(moved, dual, idx[perm, :2]), b[..., perm]
        )
        np.testing.assert_array_equal(
            one.p.choices(moved, single, idx[perm, :2]), a[..., perm]
        )
