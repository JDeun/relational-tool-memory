"""Reference for R6412 via marginalizing the recorded episode bit."""

import unittest
from fractions import Fraction

import numpy as np


def reference(c, z, mu):
    """Return episode increment and relation by context, intervention and reply."""
    if not 0 <= mu <= 1:
        raise ValueError("Invalid probability of reversal")
    context = np.asarray(z["context"], dtype=int)
    weight = np.asarray(z["weight"], dtype=np.float64)
    target = np.asarray(z["target"], dtype=int)
    answers = np.asarray(c["answers"])
    rows = {tuple(row): i for i, row in enumerate(context)}
    if len(rows) != len(context) or not np.isin(context[:, 3], (0, 1)).all():
        raise ValueError("Invalid episode contexts")
    other = np.array([rows.get((i, j, x, 1 - e, k), -1) for i, j, x, e, k in context])
    if (other < 0).any() or not np.array_equal(target, target[other]):
        raise ValueError("Unpaired episode contexts")

    # Apply the intervention as evidence on the candidate rules, not on the
    # recorded episode. Mix the joint masses before normalizing each response.
    keep = (
        (answers[:, None, :] == np.arange(2)[None, :, None])
        .reshape(-1, weight.shape[1])
        .astype(float)
    )

    def signed(mass):
        p0 = (mass * (target == 0)) @ keep.T
        p1 = (mass * (target == 1)) @ keep.T
        if np.any(p0 + p1 <= 0):
            raise ValueError("Impossible response")
        return ((p0 - p1) / (p0 + p1)).reshape(len(context), len(answers), 2)

    relation = signed(weight + weight[other])
    joint = signed((1 - mu) * weight + mu * weight[other])
    return np.stack([joint - relation, relation], axis=-1)


class ReweightReferenceTest(unittest.TestCase):
    def setUp(self):
        # Shuffled rows ensure the matching record cannot be found by a stride.
        self.rows = [(1, 4), (0, 2), (0, 0), (0, 4), (1, 0), (1, 2)]
        self.prior = [2, 9, 3, 5]
        self.labels = [0, 1, 1, 0]
        self.c = {
            "answers": np.array(
                [
                    [0, 0, 1, 1],
                    [0, 1, 0, 1],
                    [1, 0, 0, 1],
                    [0, 1, 1, 1],
                    [1, 0, 1, 0],
                    [0, 0, 0, 1],
                    [1, 1, 0, 0],
                    [1, 0, 1, 1],
                ]
            )
        }
        weights = []
        for episode, count in self.rows:
            m = count + (np.array(self.labels) == episode)
            weights.append(self.prior * (4**m + 4 ** (5 - m)))
        self.z = {
            "context": np.array([(1, 2, 9, e, k) for e, k in self.rows]),
            "target": np.tile(self.labels, (len(self.rows), 1)),
            "weight": np.array(weights),
        }

    def test_latent_source_enumeration(self):
        for mu in (
            Fraction(0),
            Fraction(1, 7),
            Fraction(1, 2),
            Fraction(5, 8),
            Fraction(1),
        ):
            actual = reference(self.c, self.z, float(mu))
            self.assertEqual(actual.shape, (6, 8, 2, 2))
            for i, a, reply in np.ndindex(6, 8, 2):
                episode, k = self.rows[i]
                joint = [Fraction(0), Fraction(0)]
                relation = [0, 0]
                for rule, y in enumerate(self.labels):
                    if self.c["answers"][a, rule] != reply:
                        continue
                    relation[y] += self.prior[rule]
                    for q in (Fraction(1, 5), Fraction(4, 5)):
                        audit = q**k * (1 - q) ** (4 - k)
                        for r, chance in ((q, 1 - mu), (1 - q, mu)):
                            joint[y] += (
                                self.prior[rule]
                                * audit
                                * chance
                                * (r if episode == y else 1 - r)
                            )
                base = Fraction(relation[0] - relation[1], sum(relation))
                full = (joint[0] - joint[1]) / sum(joint)
                np.testing.assert_allclose(
                    actual[i, a, reply],
                    [float(full - base), float(base)],
                    rtol=0,
                    atol=1e-12,
                )

    def test_neutral_and_missing_record(self):
        result = reference(self.c, self.z, 0.5)
        np.testing.assert_array_equal(result[..., 0], 0)
        for bad in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                reference(self.c, self.z, bad)
        with self.assertRaises(ValueError):
            reference(self.c, {k: v[:-1] for k, v in self.z.items()}, 0.25)
