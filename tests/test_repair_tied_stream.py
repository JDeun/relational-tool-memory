"""R6563–67 interfaces on synthetic archives, without loading model results."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_tied_data as data
import rtm_repair_tied_stream as stream
import rtm_repair_tied_trust as trust


class TiedInputTest(unittest.TestCase):
    def test_priority_pairs(self):
        # Human-checked priority cues in both orders of mention, independent
        # of the position-based labels used during scoring.
        cues = (
            ("paths this week", "반영하는지부터", "step after", "경로 계산 쪽을"),
            (
                "listings now",
                "태그 처리를 먼저",
                "breaks after",
                "시험은 리허설이 끝나고",
            ),
            (
                "case before",
                "선택할 수 있는지부터",
                "counts in the afternoon",
                "순서를 앞에",
            ),
            (
                "repr before",
                "출력 쪽을 우선",
                "comparisons next week",
                "오후 작업으로 남기고",
            ),
            (
                "code in the first",
                "데 첫 점검",
                "classes for later",
                "행 번호 표시부터",
            ),
            ("test ahead of", "전개 쪽에", "derivatives at the end", "순서와 반대로"),
        )
        for family, pair in np.ndindex(6, 4):
            direct, opposite = data.PAIRS[family][pair]
            self.assertIn(cues[family][pair], direct)
            self.assertNotIn(cues[family][pair], opposite)

    def test_paired_requests_and_display_swap(self):
        old = {k: np.array([k]) for k in ("current", "neutral", "past", "ordinary")}
        with patch.object(data.io, "load", return_value=old):
            _, inputs = data.report()
        self.assertEqual(
            set(inputs), {"current", "defer", "family", "neutral", "past", "ordinary"}
        )
        expected = set()
        for family, pairs in enumerate(data.PAIRS):
            for j, pair in enumerate(pairs):
                self.assertEqual(pair, (data.EN, data.KO)[j % 2][family][j // 2])
                self.assertNotEqual(*pair)
                for note in pair:
                    self.assertEqual(
                        any("가" <= ch <= "힣" for ch in note), bool(j % 2)
                    )
                    expected.add((family, note))
        self.assertEqual(len(expected), 48)
        self.assertEqual(inputs["current"].shape, (48, 2))
        for i, f in enumerate(inputs["family"]):
            a, b = data.base.tools.DESCRIPTIONS[f]
            prefix = data.base.tools.FAMILIES[f] + " update. "
            note = inputs["current"][i, 0].splitlines()[0].removeprefix(prefix)
            expected.remove((f, note))
            for q, when in (("current", "first"), ("defer", "later")):
                for order, (x, y) in enumerate(((a, b), (b, a))):
                    self.assertEqual(
                        inputs[q][i, order].splitlines(),
                        [
                            prefix + note,
                            f"Which behavior should the team check {when}?",
                            "A. " + x,
                            "B. " + y,
                            "Answer:",
                        ],
                    )
        self.assertFalse(expected)


class TiedStreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = stream.simulate({"mass": np.eye(2)}, np.array([1, 0]))

    def test_ticket_and_offer_balance(self):
        self.assertEqual(stream.SEED, 656601)
        ticket = self.z["ticket"]
        self.assertEqual(ticket.shape, (2, 16, 720))
        blocks = ticket.reshape(-1, 48)
        np.testing.assert_array_equal(
            np.sort(blocks), np.broadcast_to(np.arange(48), blocks.shape)
        )
        offered = self.z["offered"].reshape(2, 16, 360, 2)
        np.testing.assert_array_equal(offered.sum(-1), 1)
        self.assertEqual(np.unique(ticket.reshape(32, 720), axis=0).shape[0], 32)
        for group in range(2):
            np.testing.assert_array_equal(self.z["clean"][group], group)
            np.testing.assert_array_equal(
                self.z["observed"][:, group], self.z["damage"][:, group] ^ group
            )

    def test_schedule_and_common_draws(self):
        rates = self.z["rates"]
        self.assertEqual(rates.shape, (5, 16, 720, 2))
        np.testing.assert_array_equal(rates[0], 0.04)
        for j, (peak, length) in enumerate(((0.36, 240), (0.82, 240), (0.82, 48)), 1):
            cycle = np.repeat([[peak, 0.04], [0.04, peak]], length, axis=0)
            np.testing.assert_array_equal(rates[j, 0], np.resize(cycle, (720, 2)))
        stages = [[0.10, 0.28], [0.73, 0.07], [0.09, 0.09], [0.16, 0.68], [0.06, 0.34]]
        np.testing.assert_array_equal(
            rates[4, 0], np.repeat(stages, [131, 179, 87, 224, 99], axis=0)
        )
        for path in range(1, 16):
            np.testing.assert_array_equal(
                rates[:, path], rates[:, 0, :, ::-1] if path % 2 else rates[:, 0]
            )
        # For one shared uniform draw, any damage at the lower rate must
        # also appear at every higher rate, and equal rates match exactly.
        for i, j in np.ndindex(5, 5):
            lower = rates[i] <= rates[j]
            self.assertFalse((lower & self.z["damage"][i] & ~self.z["damage"][j]).any())


class TiedTrustTest(unittest.TestCase):
    def test_model_routing_and_precheck_time(self):
        # Opposite model projections and shuffled ticket IDs select opposite
        # sources. The second check is forced by the shared exploration coin.
        x = np.zeros((240, 1))
        x[:4, 0] = (1, 1, -1, -1)
        sample = {"middle": x, "residual": x * 0, "mlpInput": x * 0}
        coef = np.array([1.0, 0, 0, 0, 0, 0, 0])
        shape = (5, 2, 1, 4, 2)
        damage = np.zeros(shape, bool)
        damage[..., 0] = True
        z = {
            "ticket": np.array([[[1, 0, 0, 1]], [[0, 1, 1, 0]]]),
            "offered": np.tile([True, False, False, True], (2, 1, 1)),
            "explore": np.tile([False, False, False, True], (2, 1, 1)),
            "coin": np.zeros((2, 1, 4), int),
            "observed": np.zeros(shape, int),
            "damage": damage,
        }
        archive = [
            {"part": np.array([[0.25, 0.75]])},
            z,
            {"coef_qwen": coef, "coef_gemma": -coef},
            sample,
            sample,
        ]
        with patch.object(trust.io, "load", side_effect=archive):
            _, trace = trust.report()
        self.assertTrue({"damage", "clean", "rates"}.isdisjoint(trace))
        np.testing.assert_allclose(
            trace["q"][:, :2], 1 / (1 + np.exp(np.array([[-1.0, 1.0], [1.0, -1.0]])))
        )
        np.testing.assert_array_equal(trace["selected"][..., 1:3], -1)
        np.testing.assert_array_equal(trace["selected"][..., 3], 0)
        np.testing.assert_array_equal(trace["weight"][..., 3, 0], -1)
        grid = np.linspace(0.025, 0.975, 20)
        law = (1 - grid) ** 2
        start = np.average(grid, weights=law)
        for model, group in np.ndindex(2, 2):
            chosen = 1 ^ model ^ group
            view = (model, slice(None), group, 0)
            np.testing.assert_array_equal(trace["selected"][view][:, 0], chosen)
            np.testing.assert_array_equal(
                trace["weight"][view][:, 0, chosen], 2 * chosen - 1
            )
            likelihood = grid if chosen == 0 else 1 - grid
            post = np.average(grid, weights=law * likelihood)
            expected = start + (post - start) * (95 / 96) ** np.arange(1, 4)
            p = trace["belief"][view]
            np.testing.assert_allclose(p[:, 0], start, rtol=0, atol=1e-14)
            np.testing.assert_allclose(p[:, :, 1 - chosen], start, rtol=0, atol=1e-14)
            np.testing.assert_allclose(
                p[:, 1:, chosen], np.tile(expected, (5, 1)), rtol=0, atol=1e-14
            )
            np.testing.assert_allclose(
                trace["weight"][view][:, 1:3], 1 - 2 * p[:, 1:3], rtol=0, atol=1e-14
            )
