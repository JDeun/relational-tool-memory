"""Synthetic cross-checks for R6536–40. No saved study inputs are needed."""

import unittest

import numpy as np
import rtm_repair_drift_policy as policy
import rtm_repair_drift_run as run
import rtm_repair_drift_score as score
import rtm_repair_drift_trust as trust
from test_repair_drift_reference import reference


class DriftHistoryTest(unittest.TestCase):
    def test_parallel_paths_and_all_five_weight_rules(self):
        rng = np.random.default_rng(128)
        shape = (2, 2, 3, 96)
        xy = rng.uniform(-1, 1, (*shape, 2))
        xy[..., :2, :] = 0
        q = rng.random(shape[1:])
        offered = (rng.integers(2, size=(2, 3, 48, 1)) == np.arange(2)).reshape(q.shape)
        explore = rng.random(q.shape) < 0.25
        coin = rng.integers(2, size=q.shape, dtype=np.int8)
        damage = rng.random(xy.shape) < 0.25
        damage[0, ..., :64, 0] = True
        records = []
        for random in (False, True):
            record = trust.history(
                xy, q, offered, explore, coin, trust.observer(damage), random
            )
            records.append(record)
            for index in np.ndindex(shape[:-1]):
                env = index[1:]
                ref = reference(
                    xy[index],
                    q[env],
                    offered[env],
                    explore[env],
                    coin[env],
                    damage[index],
                    random,
                )
                for name in ("prior", "lifetime", "selected", "reply"):
                    np.testing.assert_array_equal(record[name][index], ref[name])
        self.assertEqual(
            trust.RULES, ("recent", "unchanged", "ignore", "lifetime", "random")
        )
        weights = trust.weights(*records)
        recent, random = records
        checked = recent["selected"][..., None] == np.arange(2)
        self.assertTrue((~checked & (recent["prior"] > 0.5)).any())
        self.assertTrue((recent["prior"] != recent["lifetime"]).any())
        self.assertTrue((recent["selected"] != random["selected"]).any())
        for index in np.ndindex(shape[:-1]):
            env = index[1:]
            args = (
                xy[index],
                q[env],
                offered[env],
                explore[env],
                coin[env],
                damage[index],
            )
            r = reference(*args)
            original = r["weight"]
            expected = [
                original,
                np.where(checked[index], original, 1),
                np.where(checked[index], original, original.clip(min=0)),
                np.where(checked[index], original, 1 - 2 * r["lifetime"]),
                reference(*args, random_source=True)["weight"],
            ]
            np.testing.assert_array_equal(weights[(slice(None), *index)], expected)

    def test_observer_only_receives_purchased_queries(self):
        xy = np.array([[1, 0.5], [0, 0], [1, 1], [0.5, 1]])
        q = np.full(4, 0.5)
        offered = np.array([True, False, False, True])
        args = (xy, q, offered, np.zeros(4, bool), np.array([1, 1, 0, 0]))
        damaged = np.array([[True, False], [False, True], [False, False], [True, True]])
        calls = []

        def observe(step, rows, source):
            calls.extend((step, i, j) for i, j in zip(rows, source, strict=True))
            return damaged[step, source]

        a = trust.history(*args, observe)
        self.assertEqual(calls, [(i, 0, a["selected"][i]) for i in (0, 3)])
        hidden = a["selected"][:, None] != np.arange(2)
        b = trust.history(*args, trust.observer(damaged ^ hidden))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])


class ReplayOrderTest(unittest.TestCase):
    def test_stable_grouping_reversal_and_both_channels(self):
        rng = np.random.default_rng(93)
        tickets = np.stack([rng.permutation(48) for _ in range(2)]).reshape(1, 2, 48)
        observed = rng.integers(3, size=(2, 1, 2, 48, 2))
        parts = np.array([[0.25, -0.75], [0.125, 0.25], [-0.5, 0.25]])
        weights = rng.choice([-1, -0.5, 0, 0.25, 1], size=(5, *observed.shape))
        bank, order = run.gather(parts, tickets, observed, weights)
        expected = np.empty((*weights.shape, 2))
        for idx in np.ndindex(weights.shape):
            expected[idx] = parts[observed[idx[1:]]] * weights[idx]
        self.assertEqual(tuple(bank.shape), (48, 20, 2, 2))
        rows = np.broadcast_to(tickets, weights.shape[:-1])
        for key in range(48):
            np.testing.assert_array_equal(bank[key].numpy(), expected[rows == key])
        restored = bank.numpy().reshape(-1, 2, 2)[order].reshape(expected.shape)
        np.testing.assert_array_equal(restored, expected)
        tickets[0, 0, 0] = tickets[0, 0, 1]
        with self.assertRaises(ValueError):
            run.gather(parts, tickets, observed, weights)

    def test_head_indices_and_chronological_reader_outputs(self):
        self.assertEqual(
            policy.HEADS[:5], ("internal", "off", "noFocus", "linear", "tanh")
        )
        self.assertEqual(policy.EXT, slice(2, 31))
        self.assertEqual(policy.MATCH, slice(31, 35))
        self.assertEqual(score.ROUTE, 27)
        self.assertEqual(
            policy.HEADS[31:],
            ("pureEpisode", "pureRelation", "soft-pureEpisode", "soft-pureRelation"),
        )
        rng = np.random.default_rng(192)
        shape = (5, 2, 1, 1, 6)
        ticket = np.array([[[1, 0, 2, 2, 0, 1]]])
        gate = np.array([-4.0, 0.5, 2])
        q = (1 + np.tanh(0.5 * gate.clip(-3, 3))) / 2
        u = {
            "margin": rng.normal(size=(2, *shape)),
            "external": rng.normal(size=(2, 2, *shape)),
            "pure": rng.normal(size=(2, 3, 2)),
            "base": np.array([-1.0, 0, 1]),
        }
        xy = rng.normal(size=(*shape, 2))
        actual = policy.decisions(u, rng.normal(size=(10, 3)), gate, q, ticket, xy)
        self.assertEqual(actual.shape, (2, 5, 35, *shape[1:]))
        x, y = xy[..., 0], xy[..., 1]
        for s in range(2):
            expected = {
                0: u["margin"][s],
                1: np.broadcast_to(u["base"][ticket], shape),
                2: x - y,
                3: u["external"][s, 0],
                4: u["external"][s, 1],
                27: q[ticket] * x - (1 - q[ticket]) * y,
            }
            for j in range(2):
                raw = u["pure"][s, :, j][ticket]
                expected[31 + j] = np.where(raw > 0, x, -y)
                expected[33 + j] = np.exp(raw) * x - y
            for head, value in expected.items():
                np.testing.assert_array_equal(actual[s, :, head], np.sign(value))


class AdoptionTest(unittest.TestCase):
    def setUp(self):
        self.rate = np.full((2, 2, 5, 35, 4, 2), 0.5)
        self.rate[:, :, 0, 0] = 0.7
        self.rate[:, :, 1, 0, 0] = 0.701
        self.rate[:, :, 1, 0, 2] = 0.695
        self.rate[:, :, 2:, 0, 2] = 0.699
        self.rate[:, :, 0, 1, 2] = 0.67
        self.rate[:, :, 0, [30, 34], 2] = 0.69
        # Only the strong scenario determines the internal comparison.
        self.rate[:, :, 0, 1, 3] = 0.9

    def test_clean_history_edges_use_group_and_reverse_second_topic(self):
        mass = np.array([[0.2, 0.5, 0.3], [0.3, 0.3, 0.4]])
        signed = np.array([[0.75, -0.25, 0], [-0.25, 0, 0.5]])
        clean = np.array([[[[0, 2], [1, 0], [2, 1]]]] * 2)
        priority = np.array([[[0, 1, 1]], [[1, 0, 1]]])
        dist = {"mass": mass, "delta": signed * mass}
        np.testing.assert_allclose(
            score.edge(dist, clean, priority),
            [[[0.75, -0.75, 0.25]], [[-0.5, 0, 0]]],
        )
        mass[0, 1] = 0
        with self.assertRaises(ValueError):
            score.edge(dist, clean, priority)

    def test_inclusive_boundaries_and_best_head_offsets(self):
        result = score.tests(self.rate)
        self.assertTrue(result["candidate"] and result["select"] and result["adopt"])
        self.assertTrue(result["check"].all())
        self.assertFalse(result["gate"][:, :, 3, :, 0].any())
        self.assertTrue((result["winner"][:, :, 2] == [30, 34]).all())

    def test_each_contrast_is_required_in_every_cell(self):
        for stamp, (rule, scenario) in enumerate(
            ((1, 2), (2, 2), (3, 2), (1, 0), (4, 2))
        ):
            with self.subTest(rule=rule, scenario=scenario):
                rate = self.rate.copy()
                rate[1, 0, rule, 0, scenario, 1] += 1e-8
                result = score.tests(rate)
                self.assertEqual(bool(result["candidate"]), stamp == 4)
                self.assertEqual(bool(result["select"]), stamp != 4)
                self.assertTrue(result["adopt"])
                np.testing.assert_array_equal(
                    np.argwhere(~result["check"]), [[1, 0, stamp, 1]]
                )

    def test_internal_comparison_uses_strongest_control_for_each_group(self):
        for head, required in ((1, 0), (2, 1), (27, 1), (31, 2)):
            with self.subTest(head=head):
                rate = self.rate.copy()
                rate[0, 1, 0, head, 2, 0] = (0.67 if head == 1 else 0.69) + 1e-8
                result = score.tests(rate)
                self.assertFalse(result["adopt"])
                self.assertTrue(result["candidate"] and result["select"])
                np.testing.assert_array_equal(
                    np.argwhere(~result["gate"][:, :, 2]), [[0, 1, 0, required]]
                )
                if required:
                    self.assertEqual(result["winner"][0, 1, 2, 0, required - 1], head)


if __name__ == "__main__":
    unittest.main()
