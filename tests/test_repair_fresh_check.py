"""Synthetic causality and conservation tests for per-tool state isolation."""

import unittest

import numpy as np
from rtm_repair_fresh_check import trace


def fixture():
    rng = np.random.default_rng(6223)
    kernel = rng.dirichlet(np.ones(5), size=(3, 2, 2, 5))
    world = rng.integers(2, size=(2, 64, 3))
    spend = rng.integers(2, size=world.shape).astype(bool)
    return kernel, world, spend


class RepairFreshCheckTest(unittest.TestCase):
    def test_interleaving_and_no_cross_tool_updates(self):
        # Uninspected requests retain state; each purchase writes the tool ID.
        kernel = np.tile(np.eye(3), (3, 2, 2, 1, 1))
        for tool in range(3):
            kernel[tool, :, 1] = np.eye(3)[tool]
        world = np.zeros((1, 64, 3), dtype=bool)
        spend = np.zeros_like(world)
        spend[:, 0] = True
        spend[0, -1, 0] = True
        local, per_tool = trace(kernel, world, spend, True)
        shared, single = trace(kernel, world, spend, False)
        self.assertEqual(local.shape, (1, 64, 3, 3))
        self.assertEqual(per_tool.shape, (1, 3, 3))
        self.assertEqual(single.shape, (1, 1, 3))
        np.testing.assert_array_equal(local[0, 0], np.eye(3)[[1, 1, 1]])
        np.testing.assert_array_equal(shared[0, 0], np.eye(3)[[1, 0, 1]])
        np.testing.assert_array_equal(local[0, 1:], np.tile(np.eye(3), (63, 1, 1)))
        np.testing.assert_array_equal(shared[0, 1], np.eye(3)[[2, 2, 2]])
        np.testing.assert_array_equal(shared[0, -1], np.eye(3)[[2, 0, 0]])
        np.testing.assert_array_equal(per_tool[0], np.eye(3))
        np.testing.assert_array_equal(single[0, 0], np.eye(3)[0])

    def test_future_and_other_tools_cannot_leak(self):
        kernel, world, spend = fixture()
        for inputs in (world, spend):
            changed_world, changed_spend = world.copy(), spend.copy()
            data = changed_world if inputs is world else changed_spend
            data[0, 23:, 1] = 1 - data[0, 23:, 1]
            for local in (False, True):
                old, end = trace(kernel, world, spend, local)
                new, changed_end = trace(kernel, changed_world, changed_spend, local)
                np.testing.assert_array_equal(old[1], new[1])
                np.testing.assert_array_equal(end[1], changed_end[1])
                np.testing.assert_array_equal(old[0, :23], new[0, :23])
                np.testing.assert_array_equal(old[0, 23, :2], new[0, 23, :2])
                if local:
                    np.testing.assert_array_equal(old[0, :, [0, 2]], new[0, :, [0, 2]])
                    np.testing.assert_array_equal(
                        end[0, [0, 2]], changed_end[0, [0, 2]]
                    )
                    self.assertFalse(np.allclose(old[0, 24, 1], new[0, 24, 1]))
                else:
                    self.assertFalse(np.allclose(old[0, 23, 2], new[0, 23, 2]))

    def test_mass_and_scalar_reference(self):
        k, w, b = fixture()
        for local in (False, True):
            before, after = trace(k, w, b, local)
            for x in (before, after):
                np.testing.assert_allclose(x.sum(-1), 1, atol=1e-13, rtol=0)
                self.assertTrue((x >= 0).all())
            # In local mode each independent chain may be replayed in isolation.
            for s in range(2):
                for slot in range(after.shape[1]):
                    state = np.eye(5)[2]
                    for t, tool in np.ndindex(64, 3):
                        if local and tool != slot:
                            continue
                        np.testing.assert_allclose(
                            before[s, t, tool], state, atol=1e-13, rtol=0
                        )
                        step = k[tool, w[s, t, tool], int(b[s, t, tool])]
                        state = sum(state[i] * step[i] for i in range(5))
                    np.testing.assert_allclose(
                        after[s, slot], state, atol=1e-13, rtol=0
                    )

    def test_bad_contract(self):
        k, w, b = fixture()
        for args in (
            (k[..., :4, :4], w, b, True),
            (k[..., :3], w, b, True),
            (k[:, 0], w, b, True),
            (k * np.nan, w, b, True),
            (0.99 * k, w, b, True),
            (k, w[:, 1:], b[:, 1:], True),
            (k, w, b[:1], True),
            (k, w + 1, b, False),
            (k, w, 2 * b, False),
            (k, w, b, 1),
        ):
            with self.assertRaises(ValueError):
                trace(*args)
        k[0, 0, 0, 0] = [-0.1, 0.1, 0.1, 0.4, 0.5]
        with self.assertRaises(ValueError):
            trace(k, w, b, False)
