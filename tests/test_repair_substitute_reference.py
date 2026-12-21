"""R6586. Independent pre-check forecasts from the sequence of purchased bits."""

import unittest

import numpy as np
from test_repair_drift_belief import reference as belief_reference


def reference(selected, reply):
    """Return posterior, last-16 and lifetime estimates before each request."""
    selected, reply = np.asarray(selected), np.asarray(reply)
    if (
        selected.shape != reply.shape
        or selected.shape[-1:] != (720,)
        or selected.dtype.kind != "i"
        or reply.dtype.kind != "i"
    ):
        raise ValueError("Expected matching signed integer paths of length 720")
    posterior = belief_reference(selected, reply)
    recent = np.empty_like(posterior)
    lifetime = np.empty_like(posterior)
    paths = selected.reshape(-1, 720)
    bits = reply.reshape(-1, 720)
    for source in (0, 1):
        # Compress each source into inspection order, independently of time gaps.
        checked = paths == source
        count = np.cumsum(checked, axis=1, dtype=np.int32)
        rows, times = np.nonzero(checked)
        prefix = np.zeros((len(paths), 721), dtype=np.int32)
        prefix[rows, count[rows, times]] = bits[rows, times]
        np.cumsum(prefix, axis=1, out=prefix)
        # Entry zero is the empty history. Never include a reply at this step.
        count -= checked
        hits = np.take_along_axis(prefix, count, axis=1)
        oldest = np.maximum(count - 16, 0)
        window = hits - np.take_along_axis(prefix, oldest, axis=1)
        recent[..., source] = ((1 + window) / (4 + count - oldest)).reshape(
            selected.shape
        )
        lifetime[..., source] = ((1 + hits) / (4 + count)).reshape(selected.shape)
    return posterior, recent, lifetime


class SubstituteReferenceTest(unittest.TestCase):
    def test_sparse_checks_and_expiration(self):
        selected = np.full(720, -1, np.int8)
        reply = selected.copy()
        selected[:340:20], reply[:340:20] = 0, 0
        reply[0] = 1
        selected[170], reply[170] = 1, 1
        posterior, recent, lifetime = reference(selected, reply)
        self.assertEqual(posterior.shape, (720, 2))
        np.testing.assert_array_equal(recent[0], [0.25, 0.25])
        np.testing.assert_array_equal(recent[320], [2 / 20, 2 / 5])
        np.testing.assert_array_equal(recent[321], [1 / 20, 2 / 5])
        np.testing.assert_array_equal(lifetime[-1], [2 / 21, 2 / 5])
        reply[170] = 0
        changed = reference(selected, reply)
        for a, b in zip((posterior, recent, lifetime), changed, strict=True):
            np.testing.assert_array_equal(a[:171], b[:171])
            np.testing.assert_array_equal(a[:, 0], b[:, 0])
            self.assertGreater(a[171, 1], b[171, 1])

    def test_batched_at_study_dimensions(self):
        rng = np.random.default_rng(178)
        selected = rng.integers(-1, 2, (4, 2, 48, 720), dtype=np.int8)
        reply = rng.integers(2, size=selected.shape, dtype=np.int8)
        reply[selected == -1] = -1
        posterior, recent, lifetime = reference(selected, reply)
        for estimates in (posterior, recent, lifetime):
            self.assertEqual(estimates.shape, (*selected.shape, 2))
            self.assertTrue(((0 < estimates) & (estimates < 1)).all())
        for row in ((0, 0, 0), (2, 1, 13), (3, 1, 47)):
            for t in (0, 1, 16, 239, 240, 480, 719):
                for source in (0, 1):
                    bits = reply[row][:t][selected[row][:t] == source]
                    for result, history in ((recent, bits[-16:]), (lifetime, bits)):
                        expected = (1 + int(history.sum())) / (4 + len(history))
                        self.assertEqual(result[row][t, source], expected)

    def test_reject_inconsistent_paths(self):
        empty = np.full(720, -1, np.int8)
        for bad in (empty[:-1], np.zeros_like(empty), -empty, empty.astype(float)):
            with self.assertRaises(ValueError):
                reference(empty, bad)


if __name__ == "__main__":
    unittest.main()
