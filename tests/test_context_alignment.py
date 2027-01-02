"""R5838. Check shuffled text alignment and group-held-out policy calibration."""

import unittest

import numpy as np
import rtm_context_data as data
import rtm_context_development as dev
import rtm_context_native as native
import rtm_context_policy as p


class ContextAlignment(unittest.TestCase):
    def test_packed_records_match_native_operations_without_labels(self):
        _, source, _, packed = data.report()
        self.assertEqual(set(packed), {"records", "devNotes", "prompts", "ids"})
        self.assertEqual(packed["ids"].shape, (224, 3))
        rng = np.random.default_rng(583800)
        records, display = rng.permutation(168), rng.permutation(224)
        strings = np.empty(168, dtype=object)
        strings[records] = packed["records"]
        questions = np.empty(224, dtype=object)
        questions[display] = packed["prompts"]
        ids = np.empty((224, 3), dtype=int)
        ids[display] = packed["ids"]
        self.assertTrue(((ids >= 0) & (ids < 168)).all())
        # Only the four development descriptions per tool can determine the center.
        centers = np.flatnonzero((records // 6 < 16) & (records % 6 >= 2))
        np.testing.assert_array_equal(packed["devNotes"], centers)
        self.assertEqual(len(centers), 64)
        for i, name in enumerate((*dev.NAMES, *native.NAMES)):
            lib = dev if i < 16 else native
            old = [
                lib.run(name, "birch", False, strict)[-1] for strict in (True, False)
            ]
            self.assertNotEqual(*old)
            np.testing.assert_array_equal(source["messages"][i], old)
            for op, style, swap in np.ndindex(2, 2, 2):
                with self.subTest(name=name, op=op, style=style, swap=swap):
                    note = lib.NOTES[name][op][style]
                    self.assertEqual(source["notes"][i, op, style], note)
                    # Use only the R5838 markers, never the future probe or target.
                    diagnostic = lib.run(name, "buttercup", bool(op), True)[-1]
                    self.assertEqual(diagnostic, old[op])
                    a, b = old[swap], old[1 - swap]
                    j = 8 * i + 4 * op + 2 * style + swap
                    self.assertEqual(
                        questions[j],
                        f"Problem: {note}\nWhich error message fits?\nA. {a}\nB. {b}\nAnswer:",
                    )
                    self.assertEqual((a, b).index(diagnostic), op ^ swap)
                    fields = 6 * i + np.array([2 + 2 * op + style, swap, 1 - swap])
                    np.testing.assert_array_equal(records[ids[j]], fields)
                    isolated = [f"Text: {s}\nMeaning:" for s in (note, a, b)]
                    np.testing.assert_array_equal(strings[fields], isolated)
                    np.testing.assert_array_equal(packed["records"][ids[j]], isolated)


def _primal(x, labels, keep, test):
    # Preserve the original displays and change the signs of their targets.
    rows = x / np.linalg.norm(x, axis=-1, keepdims=True)
    signs = 2.0 * labels[keep] - 1
    train = rows[keep].reshape(-1, x.shape[-1])
    target = np.column_stack([signs, -signs]).ravel()
    coef = np.linalg.solve(np.eye(x.shape[-1]) + train.T @ train, train.T @ target)
    return rows[test] @ coef


class GroupedReadout(unittest.TestCase):
    def test_tool_specific_dimensions_cannot_escape_a_fold(self):
        labels = np.tile(np.array([0, 1, 1, 0], dtype=np.uint8), 16)
        # Every tool has a distinct orthogonal direction shared by its four questions.
        basis = np.repeat(np.eye(28), 4, axis=0)
        basis[:64] *= (2.0 * labels - 1)[:, None]
        x = np.stack((basis, -3 * basis), axis=1)
        np.testing.assert_allclose(p.cross_predict(x, labels), 0, rtol=0, atol=1e-12)

    def test_display_signs_and_complete_training_for_transfer(self):
        rng = np.random.default_rng(39)
        x = rng.normal(size=(112, 2, 9))
        y = rng.integers(2, size=64, dtype=np.uint8)
        expected = np.empty((112, 2))
        train = np.arange(64)
        for i in range(16):
            selected = train // 4 == i
            expected[train[selected]] = _primal(x, y, train[~selected], train[selected])
        expected[64:] = _primal(x, y, train, slice(64, None))
        np.testing.assert_allclose(p.cross_predict(x, y), expected, rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            p.cross_predict(x, np.zeros(112))

    def test_calibrate_uses_only_development_and_prefers_smallest_tie(self):
        rng = np.random.default_rng(139)
        scores = rng.normal(size=(64, 2))
        labels = (scores[:, 0] > scores[:, 1]).astype(np.uint8)
        labels[::5] ^= 1
        grid = [0, 0.25, 0.5, 1, 2, 4, 8]
        desired = []
        for scale in grid:
            margin = scale * (scores[:, 0] - scores[:, 1]) / 4
            forecast = (1 + np.tanh(margin)) / 2
            desired.append(np.mean((forecast - labels) ** 2))
        scale, loss = p.calibrate(scores, labels)
        self.assertEqual(scale, grid[np.argmin(desired)])
        np.testing.assert_allclose(loss, desired, rtol=0, atol=1e-14)
        scale, loss = p.calibrate(np.ones_like(scores), labels)
        self.assertEqual(scale, 0)
        np.testing.assert_allclose(loss, 0.25, rtol=0, atol=1e-14)
        for invalid, y in (
            (np.zeros((112, 2)), labels),
            (scores, np.zeros(112)),
            (scores, np.full(64, 2)),
        ):
            with self.assertRaises(ValueError):
                p.calibrate(invalid, y)
