import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_oneaudit_check as check


def _execute(group, side, x):
    if side != 0:
        raise AssertionError("A branch must not run the second function")
    return f"{group}/{x}"


def _fixture():
    # Alternating slots have aligned, reversed, or indistinguishable centers.
    history = np.array(list(np.ndindex(8, 2, 2, 2)))
    slot = np.tile(np.arange(16), 8)
    index = np.column_stack((slot // 2, slot % 2, np.full(128, -8)))
    memory = []
    for g, l, side, v in history:
        x = f"old-{g}-{l}-{v}"
        memory.append((x, _execute(g, 0, x) if side == 0 else "other"))
    prompts = []
    for i, k in enumerate(slot):
        x = f"new-{i}"
        prompts.append((x, _execute(k // 2, 0, x) if i % 2 else "other"))
    basis = np.array([[1, 1, -1, -1], [1, -1, -1, 1], [0, 0, 0, 0]], float)
    rows = basis[np.arange(16) % 3]
    gram = rows[:, :, None] * rows[:, None, :]
    data = {
        "historyIndex": history,
        "index": index,
        "order": slot[:, None] * 4 + np.arange(4),
        "historyExample": np.array(memory),
        "example": np.array(prompts),
        "receipt": np.tile([1, 1, -1, -1], 16),
        "gram": np.repeat(gram[:, None], 4, axis=1),
    }
    rng = np.random.default_rng(121)
    readers = rng.normal(size=(6, 12, 128))
    readers[:, 0, :] = 1e-12
    readers[:, 1, :] = -1e-12
    readers[:, 2, :] = 1.01e-12
    readers[:, -1, :] = 0.8
    for w in range(4):
        readers[w, -1, (w + 1) * 16 : (w + 3) * 16] = -0.01
    fixed = {"readers": readers, "damaged": rng.integers(-1, 2, size=(2, 6, 5, 128))}
    return data, fixed


class VerifyOneAudit(unittest.TestCase):
    def setUp(self):
        self.data, self.fixed = _fixture()
        replacement = patch.object(check.tools, "execute", side_effect=_execute)
        self.execute = replacement.start()
        self.addCleanup(replacement.stop)

    def test_signed_crosschecks(self):
        conflict, state, live, decision = check.rebuild(self.data, self.fixed)
        self.assertEqual(state.shape, (4, 2, 6, 16))
        self.assertEqual(live.shape, (4, 2, 6, 128))
        self.assertEqual(live.dtype, np.bool_)
        self.assertEqual(decision.shape, (2, 4, 2, 6, 13, 128))
        clean = np.array([16, -16, 0])[np.arange(16) % 3]
        np.testing.assert_array_equal(
            conflict, np.stack([clean, clean, -clean, -clean])
        )
        self.assertTrue(np.isin(decision, [-1, 0, 1]).all())
        self.assertTrue(all(call.args[1] == 0 for call in self.execute.call_args_list))

    def test_past_repair(self):
        c, state, _, _ = check.rebuild(self.data, self.fixed)
        for w in range(4):
            np.testing.assert_array_equal(state[w, :, :2], w)
        # Fully inverted. Checking only one leaves the untested input negative.
        np.testing.assert_array_equal(state[1, :, 2, 0], [3, 2])
        np.testing.assert_array_equal(state[1, :, 3, 0], [5, 4])
        np.testing.assert_array_equal(state[1, :, 4, 0], [0, 0])
        np.testing.assert_array_equal(state[1, :, 5, 0], [1, 1])
        # Clean-channel disagreement is resolved by propagating the opposite sign.
        self.assertLess(c[2, 0], 0)
        np.testing.assert_array_equal(state[2, :, 5, 0], [0, 0])
        # Zero evidence drops the untested input.
        np.testing.assert_array_equal(state[3, :, 5, 2], [5, 4])
        # When the channel itself reverses, the wrong propagation is preserved.
        np.testing.assert_array_equal(state[0, :, 4, 1], [3, 2])

    def test_live_ties_and_selected_readers(self):
        c, state, live, decision = check.rebuild(self.data, self.fixed)
        for w in range(4):
            for k in range(16):
                i = (w + 1) * 16 + k
                expected = 1 if k % 2 else -1
                self.assertTrue(live[w, :, 1, i].all())
                self.assertFalse(live[w, :, 1, i + 16].any())
                np.testing.assert_array_equal(live[w, :, 5, i], c[w, k] > 0)
                np.testing.assert_array_equal(decision[:, w, :, 1, :, i], expected)
            self.assertEqual(live[w, 0, 1].sum(), 16)
        self.assertFalse(live[:, :, [0, 2, 3, 4]].any())
        for w, v, p in np.ndindex(4, 2, 6):
            keep = np.flatnonzero(~live[w, v, p])
            idx = state[w, v, p, keep % 16]
            write = self.fixed["damaged"][:, :, 0, :][:, idx, keep]
            np.testing.assert_array_equal(decision[:, w, v, p, 0][:, keep], write)
            values = self.fixed["readers"][idx, :, keep].T
            direct = np.where(abs(values) > 1e-12, np.sign(values), 0)
            for model in range(2):
                np.testing.assert_array_equal(
                    decision[model, w, v, p, 1:][:, keep], direct
                )

    def test_no_target_or_unrelated_slot_effect(self):
        baseline = check.rebuild(self.data, self.fixed)
        self.data["index"][:, 2] = 0
        self.data["historyIndex"][:, 2] = 0
        self.data["gram"][0] = 0
        candidate = check.rebuild(self.data, self.fixed)
        for i in (0, 1):
            np.testing.assert_array_equal(candidate[i][..., 1:], baseline[i][..., 1:])
        keep = np.arange(128) % 16 != 0
        for i in (2, 3):
            np.testing.assert_array_equal(
                candidate[i][..., keep], baseline[i][..., keep]
            )

    def test_reject_bad_data(self):
        self.data["historyExample"][2, 0] = "not-a-pair"
        with self.assertRaises(ValueError):
            check.rebuild(self.data, self.fixed)
