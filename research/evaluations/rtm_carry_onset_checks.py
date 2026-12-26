"""Validate onset transfer in the presence of completed and future spans."""

import unittest

import numpy as np
import rtm_carry_onset as study
import rtm_carry_state_checks as dense


class OnsetChecks(unittest.TestCase):
    def test_nonuniform_priors(self):
        *_, row, s = dense.inputs(7, 64)
        none, paths, p = study.review.spans(row)
        base = study.timing.prior.components()[0]
        for v, w in zip(
            study.adjust(none, paths, study.ratios(base)), (none, paths, p), strict=True
        ):
            np.testing.assert_allclose(v, w, rtol=0, atol=1e-12)
        for mix in (np.random.default_rng(1582).dirichlet(np.ones(9)), np.eye(9)[0]):
            idle, live, new = study.adjust(none, paths, study.ratios(mix))
            values, _ = study.policies(s, new, p)
            pred = study.review.predict(idle, live, values)
            np.testing.assert_allclose(
                pred[:, 3], study.reference(row, mix, s), atol=1e-12, rtol=0
            )
            for t in (0, 1, 13, 32, 63):
                scores = values[:, :, t].reshape(-1, 2, 64).transpose(0, 2, 1)
                actual = study.reference(
                    row, mix, np.pad(scores, ((0, 0), (0, 0), (1, 0)))
                )[:, t]
                np.testing.assert_allclose(
                    actual, pred[:, :, t].ravel(), atol=1e-12, rtol=0
                )

    def test_future(self):
        *_, row, s = dense.inputs(5, 64)
        mix = np.random.default_rng(1583).dirichlet(np.ones(9))

        def simulate(inputs, signals):
            none, paths, p = study.review.spans(inputs)
            return study.apply(
                (*study.adjust(none, paths, study.ratios(mix)), p), signals
            )

        a, x = simulate(row, s)
        alt = tuple(val.copy() for val in row)
        alt[-1][32:] *= 0.01
        s[:, 32:, 2] += 1
        b, y = simulate(alt, s)
        np.testing.assert_array_equal(x[:, :32], y[:, :32])
        np.testing.assert_array_equal(a[:, :, :32], b[:, :, :32])
        self.assertGreater(abs(a[:, :, 32:] - b[:, :, 32:]).max(), 1e-6)
