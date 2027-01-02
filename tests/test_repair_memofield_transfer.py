"""Post-capture R7810 regression checks on the pinned transfer artifacts."""

import unittest

import numpy as np
import rtm_repair_memoeditmap_data as edit
import rtm_repair_memofield_data as field
import rtm_repair_memointent_data as intent
from rtm_repair_memoeditmap_feature import difference, signature
from rtm_repair_memointent_verify import _display, _lexical, _semantic


def _sign(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite transfer score")
    return np.where(abs(values) <= 1e-12, 0, np.sign(values)).astype(np.int8)


def _fit_predict(training, current):
    """R7792 with both source domains pooled, no intercept or test scaling."""
    width = training.shape[1]
    rms = np.linalg.norm(training, axis=0) / np.sqrt(256)
    rms[rms == 0] = 1
    # Augment with sqrt(lambda) * I for an L2 penalty of four.
    design = np.vstack((np.tanh(training / rms), 2 * np.eye(width)))
    targets = np.r_[np.tile([1.0, -1.0], 128), np.zeros(width)]
    weights, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    if rank != width:
        raise ArithmeticError("Rank loss despite positive ridge penalty")
    return np.tanh(current / rms) @ weights


def _predict(previous, raw, lexical):
    # The new single-display estimator and new request labels play no part.
    similarity = np.stack(
        (*_semantic(raw["mid"]), *_semantic(raw["final"]), lexical), axis=-1
    ).reshape(256, 5)
    display = _display(raw["logits"]).reshape(256, 3)
    previous = np.asarray(previous, dtype=np.float64).reshape(256, 11)
    source = previous[:, 3:8]
    results = []
    for extra in (0, 1, None):
        train, test = source, similarity
        if extra is not None:
            train = np.column_stack((train, previous[:, extra]))
            test = np.column_stack((test, display[:, extra]))
        results.append(_fit_predict(train, test))
    return np.stack(results, axis=-1).reshape(64, 2, 2, 3)


def _output(runs, coef):
    """Each historical observation gets its own contrast on the same query."""
    forward = np.empty((64, 2))
    backward = np.empty_like(forward)
    for i, (history, query) in enumerate(runs):
        candidates = tuple(signature(query[0], value) for value in query[1:])
        for j, value in enumerate(history[1:]):
            old = signature(history[0], value)
            forward[i, j] = difference(old, candidates) @ coef
            backward[i, j] = difference(old, candidates[::-1]) @ coef
    np.testing.assert_array_equal(_sign(backward), -_sign(forward))
    return _sign(forward)


class FieldTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import rtm_repair_memofieldcheck_policy as policy

        cls.data = field.io.load(field.file(7804, "data"), field.PINS[7804])
        cls.saved = field.io.load(policy.file(7810, "policy"), field.PINS[7810])

    def test_three_transferred_readers(self):
        source = intent.io.load(intent.file(7789, "policy"), field.PINS[7789])[
            "margins"
        ]
        self.assertEqual(source.shape, (2, 64, 2, 2, 11))
        lexical = _lexical(self.data["texts"])
        margins = np.empty((2, 64, 2, 2, 3))
        for model, name in enumerate(field.MODELS):
            n = 7805 + model
            raw = field.io.load(field.file(n, name), field.PINS[n])
            margins[model] = _predict(source[model], raw, lexical)
            del raw
        self.assertEqual(self.saved["margins"].shape, margins.shape)
        np.testing.assert_allclose(self.saved["margins"], margins, atol=1e-12, rtol=0)
        self.assertEqual(self.saved["vote"].dtype, np.dtype(np.int8))
        np.testing.assert_array_equal(self.saved["vote"], _sign(margins))

    def test_output_transfer_and_historical_rechecks(self):
        runs = self.data["runs"]
        self.assertEqual(runs.shape, (64, 2, 3))
        self.assertEqual(self.saved["checked"].shape, (64, 3))
        np.testing.assert_array_equal(self.saved["checked"], runs[:, 0])
        # Independently re-execute the historical inputs only.
        for i, case in enumerate(field.cases()):
            pair, args = case[3:5]
            past = (repr(args), *(repr(f(*args)) for f in pair))
            np.testing.assert_array_equal(self.saved["checked"][i], past)
        coef = edit.io.load(edit.file(7771, "data"), field.PINS[7771])["coef"]
        self.assertEqual(coef.shape, (10,))
        np.testing.assert_array_equal(self.saved["output"], _output(runs, coef))


if __name__ == "__main__":
    unittest.main()
