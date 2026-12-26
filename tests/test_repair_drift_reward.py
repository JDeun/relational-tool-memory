"""Independent replay of both output rewards on the clean histories for R6543."""

import unittest

import numpy as np


def reference(choices, ticket, topic, family, point, cases, clean):
    """Average over time, preserving model, seed, reader, condition, group and path."""
    choices, ticket, topic, family, clean = map(
        np.asarray, (choices, ticket, topic, family, clean)
    )
    point, cases = np.asarray(point, dtype=float), np.asarray(cases, dtype=float)
    if (
        choices.ndim != 7
        or not all(choices.shape)
        or ticket.shape != choices.shape[-3:]
        or clean.shape != (*ticket.shape, 2)
        or topic.ndim != 1
        or family.shape != topic.shape
        or point.ndim != 3
        or point.shape[1:] != (2, 2)
        or cases.ndim != 3
        or cases.shape[0] != ticket.shape[0]
        or cases.shape[2] != 2
    ):
        raise ValueError("Incompatible choice, ticket, reward or history dimensions")
    for ids, limit in (
        (ticket, len(topic)),
        (topic, 2),
        (family, len(point)),
        (clean, cases.shape[1]),
    ):
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= limit):
            raise ValueError("Invalid ticket, topic, tool or clean history index")
    if choices.dtype.kind != "i" or choices.min() < -1 or choices.max() > 1:
        raise ValueError("Invalid action sign")
    if (
        not np.isfinite(point).all()
        or np.any((point < 0) | (point > 1))
        or not np.isfinite(cases).all()
        or np.any(cases < 0)
        or not np.allclose(cases.sum((1, 2)), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid joint masses or success probabilities")

    result = np.empty(choices.shape[:-1], dtype=np.float64)
    time = np.arange(ticket.shape[-1])
    for g, p in np.ndindex(ticket.shape[:2]):
        rows = ticket[g, p]
        source = topic[rows]
        tool = family[rows]
        history = cases[g, clean[g, p]]
        total = history.sum(-1)
        if np.any(total <= 0):
            raise ValueError("Unreachable clean history")
        # Only the requested source affects the reward. The other direction
        # integrates out by independence. Reverse the high action for source 1.
        probability = history[time, source] / total[time, source, None]
        reward = np.zeros((len(time), 2))
        for direction in (0, 1):
            high = source ^ direction
            reward += probability[:, direction, None] * point[tool, :, high]
        # Every reader sees the same clean history, even on corrupted inputs.
        # A zero sign chooses uniformly between the two actual operations.
        lookup = np.stack((reward[:, 1], reward.mean(-1), reward[:, 0]))
        signs = choices[..., g, p, :]
        result[..., g, p] = lookup[signs + 1, time].mean(-1)
    return result


class DriftRewardTest(unittest.TestCase):
    def test_both_directions_and_actions_by_enumeration(self):
        rng = np.random.default_rng(654300)
        choices = rng.integers(-1, 2, (2, 2, 3, 4, 2, 2, 5), dtype=np.int8)
        ticket = rng.integers(0, 4, choices.shape[-3:])
        topic = np.array([1, 0, 0, 1])
        family = np.array([2, 0, 1, 2])
        point = rng.random((3, 2, 2))
        cases = rng.random((2, 7, 2))
        cases /= cases.sum((1, 2), keepdims=True)
        clean = rng.integers(0, 7, (*ticket.shape, 2))
        expected = np.zeros(choices.shape[:-1])
        for g, p, t in np.ndindex(ticket.shape):
            row = ticket[g, p, t]
            left, right = cases[g, clean[g, p, t]]
            masses = np.outer(left, right)
            masses /= masses.sum()
            signs = choices[..., g, p, t]
            for a, b, action in np.ndindex(2, 2, 2):
                high = a if topic[row] == 0 else 1 - b
                selected = np.where(
                    signs == 0, 0.5, signs == (1 if action == 0 else -1)
                )
                expected[..., g, p] += (
                    selected * masses[a, b] * point[family[row], action, high]
                )
        result = reference(choices, ticket, topic, family, point, cases, clean)
        self.assertEqual(result.dtype, np.float64)
        self.assertEqual(result.shape, expected.shape)
        np.testing.assert_allclose(
            result, expected / ticket.shape[-1], atol=1e-12, rtol=0
        )

    def test_boundary_tickets_histories_and_ties(self):
        choices = np.array([1, -1, 0], np.int8).reshape(1, 1, 3, 1, 1, 1, 1)
        choices = np.broadcast_to(choices, (1, 1, 3, 1, 1, 2, 1))
        ticket = np.array([[[0], [47]]])
        point = np.zeros((6, 2, 2))
        point[0] = [[0.9, 0.1], [0.3, 0.7]]
        point[5] = [[0.8, 0.2], [0.4, 0.6]]
        cases = np.zeros((1, 5494, 2))
        cases[0, 0, 0] = 0.25
        cases[0, -1, 1] = 0.75
        clean = np.array([[[[0, 5493]], [[5493, 0]]]])
        result = reference(
            choices, ticket, np.arange(48) % 2, np.arange(48) // 8, point, cases, clean
        )
        np.testing.assert_allclose(
            result.reshape(3, 2), [[0.9, 0.2], [0.3, 0.6], [0.6, 0.4]]
        )

    def test_invalid_packets(self):
        args = {
            "choices": np.ones((1,) * 7, dtype=np.int8),
            "ticket": np.zeros((1, 1, 1), int),
            "topic": np.array([0]),
            "family": np.array([0]),
            "point": np.ones((1, 2, 2)),
            "cases": np.array([[[0.4, 0.6], [0.0, 0.0]]]),
            "clean": np.zeros((1, 1, 1, 2), int),
        }
        for field, value in (
            ("ticket", args["ticket"] - 1),
            ("ticket", args["ticket"] + 1),
            ("ticket", args["ticket"].astype(float)),
            ("topic", [2]),
            ("family", [-1]),
            ("clean", args["clean"] - 1),
            ("clean", args["clean"] + 2),
            ("clean", args["clean"] + 1),
            ("clean", args["clean"][..., :1]),
            ("choices", args["choices"] * 2),
            ("choices", args["choices"][0]),
            ("choices", args["choices"][..., :0]),
            ("point", args["point"] * np.nan),
            ("point", args["point"] * 2),
            ("cases", np.array([[[1.1, -0.1]]])),
            ("cases", args["cases"] / 2),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                reference(**{**args, field: value})
