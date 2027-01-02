"""Synthetic whole-scenario edits with shuffled and interleaved translations."""

import unittest

import numpy as np
from rtm_repair_memodaydory_slope_changes import chain, plan


def _inputs():
    codes = np.array([0, 1, 2, 4, 8, 15, 5, 10], dtype=np.uint8)
    layout = np.random.default_rng(37).permutation(32).reshape(8, 4).astype(np.int64)
    yes = np.empty((8, 4, 2), dtype=bool)
    for i, j in np.ndindex(layout.shape):
        scenario, variant = divmod(int(layout[i, j]), 4)
        source_bits = int(codes[scenario]) >> (0 if variant < 2 else 2)
        yes[i, j] = bool(source_bits & 1), bool(source_bits & 2)
    return codes, layout, yes


class SlopeChangesTest(unittest.TestCase):
    def test_original_and_row_order(self):
        codes, layout, yes = _inputs()
        for l, y in ((layout, yes), (layout[::-1, ::-1], yes[::-1, ::-1])):
            l.flags.writeable = y.flags.writeable = False
            original, scenario, bit, states = plan(l, y)
            self.assertEqual(original.dtype, np.uint8)
            np.testing.assert_array_equal(original, codes)
            for values in (scenario, bit):
                self.assertEqual(values.dtype, np.int64)
                self.assertEqual(values.shape, (64,))
            for row, (i, j, source) in enumerate(np.ndindex(y.shape)):
                group, variant = divmod(int(l[i, j]), 4)
                self.assertEqual(scenario[row], group)
                self.assertEqual(bit[row], (0 if variant < 2 else 2) + source)
                self.assertEqual(
                    (int(original[group]) >> int(bit[row])) & 1, y[i, j, source]
                )
            self.assertFalse(np.shares_memory(original, states))

    def test_every_joint_replacement_and_deletion(self):
        codes, layout, yes = _inputs()
        original, scenario, bit, states = plan(layout, yes)
        self.assertEqual(states.dtype, np.uint8)
        self.assertEqual(states.shape, (8, 17, 8))
        for group in range(8):
            selected = scenario == group
            self.assertEqual(int(selected.sum()), 8)
            np.testing.assert_array_equal(states[group, original[group]], codes)
            for replacement in range(17):
                state = states[group, replacement]
                expected = codes.copy()
                expected[group] = replacement
                np.testing.assert_array_equal(state, expected)
                if replacement == 16:
                    np.testing.assert_array_equal(state[scenario] == 16, selected)
                else:
                    result = (state[scenario] >> bit) & 1
                    np.testing.assert_array_equal(
                        result[~selected], yes.ravel()[~selected]
                    )
                    for slot in range(4):
                        pair = result[selected & (bit == slot)]
                        self.assertEqual(pair.tolist(), [(replacement >> slot) & 1] * 2)

    def test_chain_cumulative_and_restored(self):
        codes, _, _ = _inputs()
        codes.flags.writeable = False
        states = chain(codes)
        self.assertEqual(states.shape, (48, 8))
        self.assertEqual(states.dtype, np.uint8)
        for i in range(8):
            k = (i + 1) % 8
            block = states[6 * i : 6 * i + 6]
            inv, alt = 15 - int(codes[i]), int(codes[k]) ^ 5
            self.assertEqual(
                block[:, i].tolist(), [inv, inv, 16, 16, codes[i], codes[i]]
            )
            self.assertEqual(
                block[:, k].tolist(), [codes[k], 16, 16, alt, alt, codes[k]]
            )
            for j in set(range(8)) - {i, k}:
                self.assertEqual(block[:, j].tolist(), [codes[j]] * 6)
            np.testing.assert_array_equal(block[-1], codes)
        self.assertEqual(int(np.all(states == codes, axis=1).sum()), 8)
        self.assertFalse(np.shares_memory(states, codes))

    def test_translation_disagreement(self):
        _, layout, yes = _inputs()
        for index in np.ndindex(yes.shape):
            broken = yes.copy()
            broken[index] ^= True
            with self.assertRaises(ValueError):
                plan(layout, broken)

    def test_malformed(self):
        codes, layout, yes = _inputs()
        for bad in (
            None,
            layout.ravel(),
            layout.astype(np.int32),
            layout + 1,
            layout - 1,
            layout % 31,
        ):
            with self.assertRaises(ValueError):
                plan(bad, yes)
        for bad in (None, yes.reshape(8, 8), yes.astype(np.uint8)):
            with self.assertRaises(ValueError):
                plan(layout, bad)
        for bad in (None, codes[1:], codes.astype(np.int64), codes + 16, codes + 240):
            with self.assertRaises(ValueError):
                chain(bad)


if __name__ == "__main__":
    unittest.main()
