"""Independent integration over candidate directions for R6456."""

import unittest

import numpy as np


def reference(choice, topic, family, point, conditional):
    """Expected joint success per environment group, retaining all reader axes."""
    choice = np.asarray(choice)
    topic, family = np.asarray(topic, int), np.asarray(family, int)
    point = np.asarray(point, float)
    conditional = np.asarray(conditional, float)
    if (
        topic.ndim != 1
        or family.shape != topic.shape
        or conditional.ndim != 4
        or conditional.shape[-1] != 2
        or choice.shape[-4:] != (len(topic), *conditional.shape[:-1])
        or point.ndim != 3
        or point.shape[-2:] != (2, 2)
    ):
        raise ValueError("Incompatible ticket, direction or reward dimensions")
    if (
        not np.isin(topic, (0, 1)).all()
        or np.any((family < 0) | (family >= len(point)))
        or not np.isfinite(conditional).all()
        or np.any(np.abs(conditional) > 1 + 1e-12)
    ):
        raise ValueError("Invalid ticket or direction probability")
    total = np.zeros((*choice.shape[:-4], conditional.shape[0]))
    for i, (source, tool) in enumerate(zip(topic, family, strict=True)):
        sign = choice[..., i, :, :, :]
        if not np.isin(sign, (-1, 0, 1)).all():
            raise ValueError("Invalid operation sign")
        mean = conditional[..., source]
        for direction, weight in enumerate(((1 + mean) / 2, (1 - mean) / 2)):
            high = direction ^ source
            first, second = point[tool, :, high]
            reward = np.where(
                sign > 0, first, np.where(sign < 0, second, (first + second) / 2)
            )
            total += (reward * weight).mean(axis=(-2, -1))
    return total / len(topic)


class OrderedReferenceTest(unittest.TestCase):
    def test_polarity_and_ties(self):
        point = np.tile([[0.8275, 0.4], [0.4, 0.8275]], (6, 1, 1))
        conditional = np.ones((2, 512, 4, 2))
        conditional[1] *= -1
        choice = np.ones((3, 48, 2, 512, 4), dtype=np.int8)
        choice[:, 1::2] = -1
        choice[1] *= -1
        choice[2] = 0
        got = reference(
            choice, np.arange(48) % 2, np.arange(48) // 8, point, conditional
        )
        np.testing.assert_allclose(
            got, [[0.8275, 0.4], [0.4, 0.8275], [0.61375, 0.61375]], atol=1e-12, rtol=0
        )

    def test_explicit_pairs_of_independent_directions(self):
        # Unequal rewards make mistakes in family or action indexing observable.
        rng = np.random.default_rng(645601)
        point = rng.random((6, 2, 2))
        sign = rng.integers(-1, 2, (2, 3, 4, 2, 2, 4))
        topic, family = [1, 0, 0, 1], [5, 2, 3, 1]
        p = rng.random((2, 2, 4, 2))
        expected = np.zeros((2, 3, 2))
        for t, g, row, k, d0, d1 in np.ndindex(4, 2, 2, 4, 2, 2):
            a, b = p[g, row, k]
            mass = (a if d0 == 0 else 1 - a) * (b if d1 == 0 else 1 - b)
            high = d0 if topic[t] == 0 else 1 - d1
            for action in (0, 1):
                selected = sign[:, :, t, g, row, k]
                prob = (1 + (1 - 2 * action) * selected) / 2
                expected[:, :, g] += (
                    mass * prob * point[family[t], action, high] / (4 * 2 * 4)
                )
        got = reference(sign, topic, family, point, 2 * p - 1)
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)
