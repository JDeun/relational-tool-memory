"""A prior-weighted control and where its equality stops holding."""

import itertools
import unittest

import numpy as np
import rtm_repair_factor_verify as verify


def fixed(delta):
    prob, orient = verify.mix.randomize(delta)
    return {"prob": prob, "orient": orient, "sign": orient}


class TestFactor(unittest.TestCase):
    def test_arbitrary_readers_ties_and_unused_channel(self):
        d = np.array([0.12, -0.19, 0.0, 0.03])
        choices = np.array(list(itertools.product((-1, 0, 1), repeat=len(d))))
        target = np.where(np.arange(len(choices)) % 2, 1, -1)
        a, b = verify.ticket_values(choices, target, fixed(d), d)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)

    def test_shift_breaks_identity_even_without_sign_change(self):
        d = np.array([0.2, -0.2])
        x = np.array([[1, 1]])
        a, b = verify.ticket_values(x, np.ones(1), fixed(d), np.array([0.35, -0.05]))
        self.assertGreater(a[0] - b[0], 0.06)

    def test_wrong_direction_and_no_information(self):
        d = np.array([-0.4, 0.1])
        w = fixed(d)
        w["sign"] = np.ones(2)
        a, b = verify.ticket_values(np.array([[-1, 1]]), np.ones(1), w, d)
        self.assertGreater(a[0], b[0])
        with self.assertRaises(ValueError):
            verify.mix.randomize(np.zeros(2))

    def test_two_independent_signs_need_a_query_specific_direction(self):
        # Each column asks for a different sign. An external selector with
        # both signs available can also choose the requested column perfectly.
        truth = np.array(list(itertools.product((-1, 1), repeat=2)))
        scores = [
            (truth == np.outer(s, v)).mean()
            for s in itertools.product((-1, 1), repeat=4)
            for v in itertools.product((-1, 1), repeat=2)
        ]
        self.assertEqual(max(scores), 0.75)
        external = np.stack(
            [np.where(np.arange(2) == 0, left, right) for left, right in truth]
        )
        np.testing.assert_array_equal(external, truth)

    def test_threshold_orientation_and_equalities(self):
        x = np.array([[0.0, 1.0, 2.0, 3.0]] * 2)
        target = np.array([1.0, 1.0, -1.0, -1.0])
        self.assertEqual(verify.select.reader(x, target), (0, -1, 1.5))
        self.assertEqual(verify.select.reader(x, np.ones(4)), (0, 1, -np.inf))

    def test_selector_exclusion_and_ties(self):
        active = np.array([[1, -1], [1, -1], [-1, 1]])
        text = np.array([[0.0, 1.0, 2.0]])
        keep = np.array([True, True, False])
        prior = {"pure": np.array([0, 1]), "delta": np.array([0.2, -0.1])}
        for last in (-1.0, 1.0):
            p, cut = verify.select.fit(
                active, text, keep, np.array([-1, -1, last]), prior
            )
            self.assertEqual(list(p[:3]), [1, 0, -1])
            self.assertEqual(cut, np.inf)
