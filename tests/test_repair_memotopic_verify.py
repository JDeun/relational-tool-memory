"""Independent synthetic service membership and paired percentile checks."""

import unittest

import numpy as np
from rtm_repair_memotopic_cases import build
from rtm_repair_memotopic_direct import predict
from rtm_repair_memotopic_verify import _gates, _interval, verify
from test_repair_memotopic_cases import synthetic_pairs


def fixture():
    d = build(1931, pairs=synthetic_pairs())
    groups, _, order, q = np.indices((64, 2, 2, 2)).reshape(4, -1)
    scores = np.random.default_rng(923).uniform(-1, 1, (2, 64, 2, 2, 6))
    scores[:, :, 0, :, 1] = 0
    scores[1, :, :, :, 5] = 0
    sim = scores[:, groups, q].copy()
    sim[:, order == 1] = sim[:, order == 1, ::-1]
    direct = np.stack([predict(model, d["keys"], d["target"][:256]) for model in sim])
    expected = d["target"][256:]
    pred = np.broadcast_to(expected[:, None], (2, 256, 8, 2)).copy()
    pred[:, :, 1:6, 1] = 1
    pred[:, :64, 2] = expected[:64]
    pred[:, 4::8, 6, 0] ^= 1
    pred[1, -1, 7, 1] = 1
    y = {
        "sim": sim,
        "direct": direct,
        "pred": pred,
        "laneLogits": np.eye(2)[pred[..., 0]],
        "amountLogits": np.eye(8)[pred[..., 1] - 1],
    }
    actions = np.concatenate((pred, direct), axis=2)
    correct = (actions == expected[:, None, :]).all(-1)
    approved = np.empty_like(correct)
    for m, r, a in np.ndindex(2, 256, 17):
        lane, amount = actions[m, r, a]
        approved[m, r, a] = d["allowed"][256 + r, lane, amount - 1]
    grouped = correct.reshape(2, 32, 8, 17)
    complete = grouped[:, :, 4:].all(2)
    rate = complete.mean(1)
    draws = np.random.default_rng(808602).integers(32, size=(4096, 32))
    sample = complete[:, draws].mean(2)
    contrasts = np.stack(
        (sample[..., 0] - sample[..., 2], sample[..., 0] - sample[..., 8:].max(-1)),
        axis=-1,
    )
    interval = np.percentile(contrasts, [2.5, 97.5], axis=1).transpose(1, 2, 0)
    passed = np.array([True, False])
    z = {
        "correct": correct,
        "approved": approved,
        "accuracy": correct.mean(1),
        "approval": approved.mean(1),
        "clear": grouped[:, :, :4].mean((1, 2)),
        "complete": complete,
        "rate": rate,
        "byLanguage": complete.reshape(2, 2, 16, 17).mean(2),
        "flip": np.array([[0, 32], [0, 32]]),
        "restored": passed.copy(),
        "delta": np.column_stack(
            (rate[:, 0] - rate[:, 2], rate[:, 0] - rate[:, 8:].max(1))
        ),
        "interval": interval,
        "pass": passed.copy(),
        "both": passed.copy(),
        "internal": passed.copy(),
    }
    return d, y, z


class TestTopicReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = fixture()

    def test_decisions_and_success(self):
        result = verify(*self.args)
        self.assertEqual(result.keys(), self.args[2].keys())
        np.testing.assert_array_equal(result["internal"], [True, False])

    def test_direct_winner_is_selected_again_for_every_draw(self):
        complete = np.zeros((2, 32, 17), bool)
        complete[:, :, 0] = True
        complete[:, :16, 8] = True
        complete[:, 16:, 9] = True
        interval = _interval(complete)
        self.assertTrue((interval[:, 1, 1] <= 0.5).all())
        np.testing.assert_array_equal(interval[0], interval[1])

    def test_corrupted_observation_comparator_and_outcomes(self):
        for index, name in (
            (0, "keys"),
            (0, "match"),
            (0, "target"),
            (0, "allowed"),
            (1, "direct"),
            (1, "pred"),
            (2, "flip"),
            (2, "complete"),
            (2, "interval"),
            (2, "byLanguage"),
            (2, "internal"),
        ):
            args = list(self.args)
            v = args[index][name].copy()
            v.flat[0] = 0 if v.flat[0] else 1
            args[index] = {**args[index], name: v}
            with self.subTest(key=name), self.assertRaises(AssertionError):
                verify(*args)

    def test_preregistered_integer_cutoffs(self):
        wins = np.zeros((2, 17), int)
        wins[:, :6] = [24, 20, 22, 23, 23, 20]
        wins[:, 8] = 22
        clear = np.zeros_like(wins)
        clear[:, :2] = [122, 123]
        restored = np.ones(2, bool)
        interval = np.full((2, 2, 2), 0.01)

        def gates():
            result = _gates(wins, clear, restored, interval)
            self.assertTrue(all(v[1] for v in result.values()))
            return tuple(v[0] for v in result.values())

        self.assertEqual(gates(), (True, True, True))
        for array, key, bad, stage in (
            (wins, (0, 0), 23, 0),
            (wins, (0, 1), 21, 0),
            (wins, (0, 5), 21, 0),
            (clear, (0, 0), 121, 0),
            (clear, (0, 1), 124, 0),
            (wins, (0, 3), 24, 1),
            (wins, (0, 4), 24, 1),
            (wins, (0, 2), 23, 2),
            (wins, (0, 8), 23, 2),
            (interval, (0, 1, 0), 0, 2),
        ):
            saved = array[key]
            array[key] = bad
            self.assertEqual(gates(), tuple(i < stage for i in range(3)))
            array[key] = saved


if __name__ == "__main__":
    unittest.main()
