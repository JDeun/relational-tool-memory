"""Known stream ranks, unequal first-ticket quality, and randomized coverage."""

import unittest

import numpy as np
import rtm_repair_iodelta_bank as bank
import rtm_repair_iodelta_data as earlier
import rtm_repair_streamcheck_verify as audit
from rtm_repair_casewrite_tools import library
from rtm_repair_unique_inputs import inputs
from rtm_repair_unique_text import TEMPLATES


def fixture():
    hist, _, examples = earlier.panel(bank.SUPPORT, bank.SUPPORT_TEXT, None)
    index, prompt, live = audit.src.prev.panel(inputs(), TEMPLATES)
    x, y = library()
    data = {
        "historyIndex": hist,
        "historyExample": examples,
        "index": index,
        "prompt": prompt,
        "example": live,
        "inputs": x,
        "outputs": y,
    }
    policy = audit.probes.observe(data)
    policy["states"] = audit.probes.SIGNS
    policy["plan"] = audit.probes.decisions(policy["observed"], policy["diagnosis"])
    policy["calls"] = np.array([2, 2, 2, 2, 0, 2])
    policy["position"] = np.arange(256) // 64 * 8 + np.arange(256) % 8
    return data, policy


class StreamVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.policy = fixture()
        cls.index = cls.data["index"]
        cls.rank = cls.policy["position"]
        truth = 1 - 2 * cls.index[:, 2]
        choices = np.zeros((2, 4, 15, 256), dtype=np.int8)
        choices[:, :, 13] = np.where(cls.rank < 2, truth, -truth)
        choices[:, :, 1] = truth
        for i, sign in enumerate((1, -1, -1, 1)):
            choices[:, i, 9] = sign * truth
        cls.previous = {"choice": choices}
        cls.want = audit.expected(choices, cls.index, cls.rank)

    def test_positions_and_replay(self):
        positions = audit.replay(self.data, self.policy)
        np.testing.assert_array_equal(positions, self.rank)
        self.assertEqual(positions[64], 8)
        for length in (4, 8, 16, 32):
            np.testing.assert_array_equal(
                np.bincount(self.index[positions < length, 0]), np.full(8, length)
            )
        shuffled = self.index[np.random.default_rng(31).permutation(256)]
        ranks = audit.positions(shuffled)
        for g in range(8):
            np.testing.assert_array_equal(ranks[shuffled[:, 0] == g], np.arange(32))

    def test_tampered_probes(self):
        for key in (
            "historyReply",
            "diagnosticReply",
            "liveReply",
            "plan",
            "states",
            "parsed",
            "calls",
            "position",
        ):
            value = self.policy[key].copy()
            value.flat[0] = "!" if value.dtype.kind == "U" else value.flat[0] + 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.replay(self.data, dict(self.policy, **{key: value}))
        idx = self.index.copy()
        idx[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "stream"):
            audit.positions(idx)

    def test_live_coverage_and_fallback(self):
        rate = self.want["rate"]
        np.testing.assert_array_equal(
            rate[:, :, :, 3][..., self.rank >= 2], rate[:, :, :, 4][..., self.rank >= 2]
        )
        for j, p in enumerate((0.0, 0.1, 0.3, 0.5, 1.0)):
            np.testing.assert_allclose(rate[:, :, j, 3][..., self.rank < 2], 1 - p)
            np.testing.assert_allclose(rate[0, :, j, 0, :, 9], 1 - p)
            english = self.index[:, 1] == 0
            np.testing.assert_allclose(rate[1, :, j, 0, :, 9][..., english], 1 - p)
            np.testing.assert_allclose(rate[1, :, j, 0, :, 9][..., ~english], 0.5)
        for i, n in enumerate((4, 8, 16, 32)):
            mean = self.want["mean"][i, 0, 1, 0, :, 0, 13]
            p = 2 / n
            no_probe = p * 0.86 + (1 - p) * 0.14
            self.assertAlmostEqual(mean[3], p + (1 - p) * 0.14)
            self.assertAlmostEqual(mean[4], no_probe)
            self.assertAlmostEqual(mean[5], p + (1 - p) * no_probe)
            self.assertGreater(mean[5], mean[3])

    def test_comparisons_and_languages(self):
        # First-sign reader succeeds after both support replays. An exact
        # role reader is perfect only after buying a generic diagnostic.
        gap = np.array([[0.25, 0.14, 0.0]] * 2)
        np.testing.assert_allclose(self.want["delta"], gap, atol=1e-14)
        np.testing.assert_allclose(
            self.want["leave"], np.tile(gap, (8, 1, 1)), atol=1e-14
        )
        language = self.want["language"]
        np.testing.assert_allclose(language[:, :, 0, 0, 9], [[1, 1], [1, 0.5]])
        np.testing.assert_allclose(language[:, :, 5, 0, 9], 0.5 + 1 / 32)

    def test_control_membership(self):
        means = np.full((6, 2, 15), 0.2)
        means[0, :, 9] = 0.9
        means[0, :, 14] = 0.6
        means[5, :, 9] = 0.4
        means[3, :, 12] = 0.8
        means[4] = 1.0
        means[:, :, [0, 8, 11]] = 1.0
        np.testing.assert_allclose(audit.gaps(means), [[0.5, 0.3, 0.1]] * 2)

    def test_first_prefix_does_not_use_later_requests(self):
        choices = self.previous["choice"].copy()
        choices[..., self.rank >= 4] *= -1
        changed = audit.expected(choices, self.index, self.rank)
        np.testing.assert_array_equal(changed["mean"][0], self.want["mean"][0])
        self.assertFalse(np.array_equal(changed["mean"][-1], self.want["mean"][-1]))

    def test_full_verification(self):
        def run():
            return audit.verify(self.data, self.previous, self.policy, self.want)

        result = run()
        self.assertEqual(result["responses"], 576)
        self.assertEqual(result["checked"], 1920000)
        self.assertEqual(result["means"], 36000)
        for name, values in self.want.items():
            old = values.flat[0]
            try:
                values.flat[0] += 0.01
                with self.subTest(name=name), self.assertRaises(ValueError):
                    run()
            finally:
                values.flat[0] = old
