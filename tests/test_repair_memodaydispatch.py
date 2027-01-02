import unittest

import numpy as np
import rtm_repair_memodaydispatch_data as data
import rtm_repair_memodaydispatch_fit as fit
import rtm_repair_memodaydispatch_policy as policy
import rtm_repair_memodaydispatch_score as score
import rtm_repair_memodaydispatch_verify as verify

eq = np.testing.assert_array_equal


def fixture():
    world = data.world(9081013)
    obs = {k: world[k][None] for k in ("history", "past", "source", "screen")}
    truth = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (64, 1, 1))
    # Each synthetic reader exactly parses its selected source.
    obs["panel"] = np.broadcast_to(truth.transpose(2, 0, 1), (2, 3, 3, 2, 64, 4))
    obs["erased"] = np.broadcast_to(truth[..., 0], (2, 64, 4))
    learned = fit.fit(obs["history"], world["random"][None])
    return obs, learned, truth


class DispatchTest(unittest.TestCase):
    def test_probe_ties_and_distinctness(self):
        x = np.zeros((64, 24), int)
        x[0] = 1
        d, ids = fit.pick(x)
        eq(ids, [1, 0, 2, 3, 4, 5, 6, 7])
        eq(ids, verify._plan(x)[1])
        eq(d[0, 1:], np.full(63, 24))
        with self.assertRaises(ValueError):
            fit.fit(x[None], np.zeros((1, 8), int))
        x[3, 2] = 2
        with self.assertRaises(ValueError):
            fit.pick(x)

    def test_change_shared_not_absolute_bit(self):
        # Both probes agree on the source but only the first one switched.
        # Equal distances favor the first selected probe, except for own observations.
        d = np.zeros((64, 64), int)
        d[2, :] = 7
        d[3, :] = 8
        d[:, 2] = 7
        d[:, 3] = 8
        np.fill_diagonal(d, 0)
        past = np.arange(64) % 2
        ids = np.array([8, 1])
        bits = np.array([1, 1])
        shared, conf = policy.route(past, d, ids, bits, True)
        own, ownconf = policy.route(past, d, ids, bits, False)
        eq(shared[[8, 1, 2, 3]], [1, 1, 1, 0])
        eq(conf[[8, 1, 2, 3]], [0, 0, 2, 1])
        eq(own[[8, 1, 2, 3]], [1, 1, 0, 1])
        eq(ownconf[[8, 1, 2, 3]], [0, 0, 1, 1])
        eq(past, np.arange(64) % 2)
        with self.assertRaises(ValueError):
            policy.route(past, d, np.array([1, 1]), bits, True)

    def test_twins_and_agreement_control(self):
        obs, learned, truth = fixture()
        result = policy.simulate(obs, learned)
        probes = learned["chosen"][0]
        eq(result["replies"][0], obs["source"][0][..., probes])
        for method in (0, 1):
            eq(
                result["choice"][0, :, :, method][..., probes[0]],
                result["replies"][0, :, :, 0],
            )
        eq(result["choice"][:, :, 0, [0, 2]], 1 - result["choice"][:, :, 1, [0, 2]])
        eq(result["confidence"][:, :, 0], result["confidence"][:, :, 1])
        counts = score.totals(result["pred"], obs["source"], truth)
        self.assertTrue((counts[..., 1] == 128).all())
        self.assertTrue((counts[..., 7, 0] == 128).all())
        self.assertTrue((counts.sum(2)[..., [3, 6], 0] == 128).all())
        bad = obs["source"].copy()
        bad[0, 0, 1, 0] = bad[0, 0, 0, 0]
        with self.assertRaises(ValueError):
            score.totals(result["pred"], bad, truth)

    def test_only_privileged_control_can_see_unqueried_changes(self):
        obs, learned, _ = fixture()
        before = policy.simulate(obs, learned)
        i = np.setdiff1d(np.arange(64), learned["chosen"])[0]
        obs["source"][0, 3, :, i] ^= 1
        after = policy.simulate(obs, learned)
        for key in ("choice", "confidence", "replies"):
            eq(before[key], after[key])
        eq(before["pred"][:, :, :, :, :7], after["pred"][:, :, :, :, :7])
        self.assertEqual(np.count_nonzero(before["pred"] != after["pred"]), 8)
        obs["screen"][0, i] ^= 1
        with self.assertRaises(ValueError):
            policy.simulate(obs, learned)

    def test_matched_thresholds_are_separate(self):
        counts = np.full((96, 4, 2, 2, 8, 2), 64)
        counts[:, 0, :, :, :, 0] = [72, 64, 70, 64, 70, 70, 70, 80]
        counts[:, 3, :, :, 1, 0] = 66
        source = np.zeros((96, 4, 2, 64), int)
        source[:, :, 1] = 1
        choices = np.zeros((96, 4, 2, 4, 64), int)
        result = score.grade(counts, choices, source)
        self.assertTrue(result["useful"])
        self.assertTrue(result["unique"])
        self.assertTrue((result["sourceAccuracy"] == 0.5).all())
        eq(result["ci"][0, 0, 1, 0], [8, 8])
        counts[:, 0, :, 1, 5, 0] = 71
        result = score.grade(counts, choices, source)
        self.assertTrue(result["useful"])
        self.assertFalse(result["unique"])
        counts[:, 3, :, 1, 1, 0] = 67
        self.assertFalse(score.grade(counts, choices, source)["useful"])
