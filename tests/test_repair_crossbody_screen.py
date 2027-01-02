"""Independent screen checks, using only synthetic predictions after R6672."""

import unittest

import numpy as np
import rtm_repair_crossbody_policy as policy
import rtm_repair_crossbody_score as score
import rtm_repair_crossbody_verify as audit

data = policy.data


def pinned(n, label):
    if n > 6672:
        raise ValueError("Screen tests must not use new predictions")
    path = data.io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
    return data.io.load(path, data.PINS[n])


class ScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = pinned(6672, "crossbody-data")
        cls.stream = pinned(6590, "replica-stream")
        cls.trust = pinned(6591, "replica-trust")
        cls.parts = pinned(6412, "reweight-channel")["part"]
        cls.topic = pinned(6596, "replica-score")["topic"].astype(int)
        cls.first = pinned(6598, "replica-harm")["literalGold"][:, 0].astype(int)
        cls.clean, cls.error = audit.histories(cls.a, cls.stream, cls.trust, cls.parts)
        cls.reward = audit.rewards(
            cls.clean,
            cls.topic,
            cls.a["family"],
            pinned(6441, "source-mass"),
            pinned(6402, "focus-score")["point"],
        )
        cls.targets = score.targets(cls.a)

    def test_observation_times_and_acquisition_integrity(self):
        self.assertEqual(self.error, 0)
        self.assertEqual(self.clean.shape, (48, 4, 2, 16, 2))
        self.assertEqual(self.a["time"].size, 6144)
        for i, (s, g, p) in enumerate(np.ndindex(4, 2, 16)):
            key = (2, 4, 5, 6)[s], g, p
            times = self.a["time"][s, g, p]
            np.testing.assert_array_equal(
                self.stream["ticket"][key][times], np.arange(48)
            )
            np.testing.assert_array_equal(
                self.clean[:, s, g, p], self.stream["clean"][key][times]
            )
            self.assertEqual(len(set(times)), 48, i)
        for name in ("time", "history"):
            changed = self.a[name].copy()
            changed.flat[0] += 1
            with self.assertRaises(AssertionError):
                audit.histories(
                    {**self.a, name: changed}, self.stream, self.trust, self.parts
                )

    def test_all_expected_actions_and_literal_key(self):
        edge, text, priority = self.targets
        self.assertEqual(edge.shape, (48, 4, 2, 16))
        self.assertEqual(self.reward.shape, (3, 48, 4, 2, 16))
        for i, sign in enumerate((-1, 0, 1)):
            np.testing.assert_allclose(
                self.reward[i], 0.61375 + sign * 0.21375 * edge, rtol=0, atol=1e-12
            )
        np.testing.assert_array_equal(priority, np.where(self.topic, -1, 1))
        self.assertEqual(np.count_nonzero(self.topic != self.first), 24)
        for style, role in enumerate(text):
            desired = self.topic if style in (14, 15) else self.first
            np.testing.assert_array_equal(role, np.where(desired, -1, 1))

    def test_metrics_include_ties_and_use_each_roles_own_fallback(self):
        rng = np.random.default_rng(667901)
        shape = (2, 7, 18, 2, 48, 4, 2, 16)
        signs = rng.integers(-1, 2, size=shape, dtype=np.int8)
        signs[:, 0, :, 0] = self.targets[2][:, None, None, None]
        signs[:, 0, :, 1] = self.targets[1][..., None, None, None]
        signs[:, 1] = 0
        signs[:, 2] = -signs[:, 0]
        active = rng.random((4, 18, 2, 48)) < 0.5
        active[2] = True
        active[3] = False
        actual = score.metrics(signs, active, *self.targets)
        expected = audit.replay(
            signs * 3.5, active, self.reward, self.topic, self.first
        )
        self.assertEqual(actual.shape, (2, 4, 7, 18, 4, 2, 16, 4))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual[:, 3, ..., 1], 0)
        np.testing.assert_array_equal(actual[:, 3, ..., 2:], 1)
        np.testing.assert_allclose(actual[:, 2, 1, ..., 0], 0.61375, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual[:, 2, 1:3, ..., 1], 1)
        np.testing.assert_array_equal(actual[:, 2, 1:3, ..., 2:], 0)
        for role, metric in ((0, 3), (1, 2)):
            match = (~active[:, :, role]).mean(-1)
            np.testing.assert_array_equal(actual[0, :, 2, :, 0, 0, 0, metric], match)
        signs[0, 0, 0, 0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            score.metrics(signs, active, *self.targets)

    def test_gate_swap_and_strict_thresholds(self):
        rng = np.random.default_rng(667902)
        logits = rng.integers(-4, 5, size=(2, 96, 2, 2)).astype(float)
        logits[:, 0] = [[3, 1], [3, 1]]
        task = rng.integers(-1, 2, size=1752).astype(float)
        task[self.a["row"] == 0] = 1
        center = np.array([0.0, -0.5])
        scores, active, ordinary = policy.activation(self.a, task, logits, center)
        np.testing.assert_array_equal(scores[:, 0], 0)
        self.assertEqual(active.shape, (4, 18, 2, 48))
        self.assertEqual(ordinary.shape, (4, 24))
        all_rows = np.column_stack((active.reshape(4, -1), ordinary))
        for i, key in enumerate(self.a["row"]):

            def direction(probe, key=key):
                left, right = logits[probe, key]
                return (left[0] + right[1] - left[1] - right[0]) / 2

            raw = direction(1)
            order = direction(0) - center[self.a["locale"][key]]
            expected = (task[i] > 0 and raw > 0, task[i] > 0 and order > 0, True, False)
            self.assertEqual(tuple(all_rows[:, i]), expected)
        swapped = logits[:, :, ::-1, ::-1]
        outputs = policy.activation(self.a, task, swapped, center)
        for before, after in zip((scores, active, ordinary), outputs, strict=True):
            np.testing.assert_array_equal(before, after)
        reverse, _, _ = policy.activation(self.a, task, logits[:, :, ::-1], -center)
        np.testing.assert_array_equal(reverse, -scores)
        for bad in (logits[:, :-1], np.full_like(logits, np.nan)):
            with self.assertRaises(ValueError):
                policy.activation(self.a, task, bad, center)

    def test_prior_order_probes_transfer_by_sentence_and_language(self):
        original = pinned(6655, "orderprobe-data")
        earlier = pinned(6658, "orderprobe-gate")
        canonical = list(data.prev.canonical())
        rows = {text: i for i, text in enumerate(original["question"])}
        common = [i for i, text in enumerate(self.a["question"]) if text in rows]
        self.assertEqual(len(common), 56)
        previous = [canonical.index(self.a["question"][i]) for i in common]
        np.testing.assert_array_equal(np.sort(previous), np.arange(12, 68))
        for model, name in enumerate(("qwen", "gemma")):
            packet = pinned(6656 + model, "orderprobe-" + name)
            logits = np.zeros((2, 96, 2, 2))
            for i in common:
                key = rows[self.a["question"][i]]
                np.testing.assert_array_equal(
                    self.a["ask"][0, i], original["prompt"][key]
                )
                logits[0, i] = packet["logits"][key]
            scores, active, _ = policy.activation(
                self.a, np.ones(1752), logits, earlier["center"][model]
            )
            np.testing.assert_array_equal(
                scores[1, common], earlier["score"][model, 0, previous]
            )
            self.assertFalse(active[0].any())
            for i, key in zip(common, previous, strict=True):
                positions = self.a["row"][:1728] == i
                self.assertEqual(positions.sum(), 24)
                np.testing.assert_array_equal(
                    active[1].ravel()[positions], earlier["score"][model, 0, key] > 0
                )

    def test_independent_prefix_task_and_gate_replay(self):
        rng = np.random.default_rng(667903)
        train = rng.normal(size=(120, 15))
        query = rng.normal(size=(1752, 15))
        x = np.vstack((train, query)) - train.mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        design = np.column_stack((x, np.ones(len(x))))
        penalty = np.diag([0.1] * 15 + [0])
        y = np.where(np.arange(120)[:, None] < [48, 96], 1, -1)
        coef = np.linalg.solve(
            design[:120].T @ design[:120] + penalty, design[:120].T @ y
        )
        strength, task = (design[120:] @ coef).T
        features = np.zeros((18, 2, 48, 2, 7))
        features[..., 6] = strength[:1728].reshape(18, 2, 48, 1)
        fitted = {"task": task, "strength": strength, "features": features}
        logits = rng.normal(size=(2, 96, 2, 2))
        capture = {"middle_mean": query, "askLogits": logits}
        center = np.array([0.1, -0.1])
        active, ordinary, errors = audit.gates(self.a, capture, fitted, train, center)
        _, mask, general = policy.activation(self.a, task, logits, center)
        np.testing.assert_array_equal(active, mask)
        np.testing.assert_array_equal(ordinary, general)
        self.assertLess(max(errors), 1e-10)
        features[-1, -1, -1, -1, 6] += 0.25
        with self.assertRaises(AssertionError):
            audit.gates(self.a, capture, fitted, train, center)


if __name__ == "__main__":
    unittest.main()
