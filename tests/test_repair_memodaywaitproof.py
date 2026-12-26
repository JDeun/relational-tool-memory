"""Small observation trees with known optimal parallel inspection costs."""

import unittest

import numpy as np
import rtm_repair_memodaywaitproof_schedule as schedule

eq = np.testing.assert_array_equal


class WaitProofTest(unittest.TestCase):
    def check_plan(self, paths, weights, cap, expected):
        log, weights = np.asarray(paths), np.asarray(weights)
        order, rounds, minimum = schedule.optimize(log.copy(), weights.copy(), cap)
        eq(order.shape, (len(paths), 8))
        eq(rounds.shape, order.shape)
        eq(np.sort(order, axis=1), np.sort(log[:, :, 0], axis=1))
        eq(rounds[:, -1], expected)
        self.assertEqual(minimum, int(weights @ rounds[:, -1]))

        # Indistinguishable histories must dispatch the same set, even when
        # the current batch will produce different replies across paths.
        dispatch = {}
        for path, sites, stages in zip(paths, order, rounds, strict=True):
            replies = dict(path)
            self.assertEqual(stages[0], 1)
            self.assertTrue(np.isin(np.diff(stages), [0, 1]).all())
            history = ()
            for stage in range(1, stages[-1] + 1):
                batch = tuple(sorted(sites[stages == stage]))
                self.assertLessEqual(len(batch), cap)
                self.assertEqual(dispatch.setdefault(history, batch), batch)
                history += (tuple((site, replies[site]) for site in batch),)

    def test_same_future_sites_in_different_positions(self):
        paths = [
            [(63, 0), (2, 0), (8, 1), (3, 0), (9, 0), (4, 0), (10, 1), (5, 0)],
            [(63, 1), (10, 0), (6, 1), (9, 1), (7, 0), (8, 0), (11, 0), (12, 0)],
        ]
        # The common first batch {8,9,10,63} is not a prefix of either path.
        self.check_plan(paths, [2, 3], 1, [8, 8])
        self.check_plan(paths, [2, 3], 4, [2, 2])

    def test_only_one_safe_address_before_each_branch(self):
        paths = [
            [(13, 0)] + [(i, 0) for i in range(7)],
            [(13, 1), (22, 0)] + [(i, 1) for i in range(14, 20)],
            [(13, 1), (22, 1)] + [(i, 0) for i in range(30, 36)],
        ]
        # Only site 13 is certain. Its positive branch must also wait on 22.
        self.check_plan(paths, [6, 1, 3], 4, [3, 4, 4])
        self.check_plan(paths, [6, 1, 3], 7, [2, 3, 3])

    def test_weights_decide_which_discriminator_to_defer(self):
        # Five shared sites, an all-zero path and five single-positive paths.
        # Each path has three private sites. At cap four the all-zero path
        # and the path whose positive site was deferred need a third round.
        paths = []
        for i in range(6):
            common = [(j, int(j == i)) for j in range(1, 6)]
            private = [(10 + i * 3 + j, 0) for j in range(3)]
            paths.append(common + private)
        for lightest in (1, 3, 5):
            with self.subTest(lightest=lightest):
                weights = np.array([7, 9, 6, 8, 4, 5])
                weights[lightest] = 1
                expected = np.full(6, 2)
                expected[[0, lightest]] = 3
                self.check_plan(paths, weights, 4, expected)
