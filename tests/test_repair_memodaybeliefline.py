"""Synthetic probe paths, change mechanisms and adversarial audit inputs."""

import unittest

import numpy as np
from rtm_repair_memodaybeliefline_data import compile_paths
from rtm_repair_memodaybeliefline_exact import verify
from rtm_repair_memodaybeliefline_policy import world

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


class BeliefLineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        table = compile_paths()
        cls.inputs = {k: table[k] for k in ("ranks", "bits", "likelihood", "posterior")}
        cls.candidate = table["candidate"]

    def test_probability_mass_and_audit_in_arbitrary_order(self):
        idx = np.random.default_rng(19).permutation(256)
        verify(**{k: v[idx] for k, v in self.inputs.items()})
        like = self.inputs["likelihood"]
        close(like.sum(axis=0), np.ones(3), atol=1e-12, rtol=0)
        eq(np.sort(like[:, 0] * 64), np.repeat([0, 1], [192, 64]))
        self.assertTrue((like[:, 2] > 0).all())
        post = self.inputs["posterior"]
        close(like.mean(axis=1) @ post, np.full(32, 0.5), atol=1e-12, rtol=0)

    def test_random_order_mass_by_sequential_sampling_without_replacement(self):
        # Every boundary and direction gives one urn of 32 bits.
        ones = np.concatenate([np.arange(32), np.arange(32, 0, -1)])
        left = np.broadcast_to(ones, (256, 64)).copy()
        mass = np.ones(left.shape)
        for i, bit in enumerate(self.inputs["bits"].T):
            mass *= np.where(bit[:, None], left, 32 - i - left) / (32 - i)
            left -= bit[:, None]
        close(mass.mean(1), self.inputs["likelihood"][:, 2], atol=1e-14, rtol=0)

    def test_symmetry_and_observation_priority(self):
        ranks, bits = self.inputs["ranks"], self.inputs["bits"]
        like, p = self.inputs["likelihood"], self.inputs["posterior"]
        eq(bits, 1 - bits[::-1])
        # Complement symmetry applies to matched designs. Conflicting paths
        # may use different probes when the line search breaks a tie.
        same = (ranks == ranks[::-1]).all(1)
        self.assertTrue(same.any())
        close(like[same], like[::-1][same])
        close(p[same], 1 - p[::-1][same], atol=1e-12)
        eq(np.take_along_axis(p, ranks, axis=1), bits)
        hard, line, guard, majority = self.candidate.transpose(1, 0, 2)
        for decision in (hard, line, guard, majority):
            eq(np.take_along_axis(decision, ranks, axis=1), bits)
        eq(hard, np.round(p, 12) > 0.5)
        vote = np.repeat((bits.sum(1) > 4)[:, None], 32, axis=1)
        np.put_along_axis(vote, ranks, bits, axis=1)
        eq(majority, vote)
        eq(guard, np.where(like[:, :1] > 0, line, vote))

    def test_synthetic_world_pairs_and_held_out_two_flips(self):
        history, states = world(43)
        self.assertEqual(states.shape, (4, 64, 32))
        eq(states[:, :32], 1 - states[:, 32:])
        line, single, moved, double = states
        eq((line != single).sum(1), np.ones(64))
        eq((line != double).sum(1), np.full(64, 2))
        rank = line[:32].sum(0)
        distances = (history[:, :, None] != history[:, None, :]).sum(0)
        eq(distances, np.abs(rank[:, None] - rank))
        for maps in (line, moved):
            positions = maps[:32].sum(0)
            eq(np.sort(positions), np.arange(32))
            eq(maps[:32], positions >= np.arange(1, 33)[:, None])
        self.assertFalse(np.array_equal(line, moved))

    def test_replay_from_prefixes_on_permuted_sites(self):
        history, states = world(77)
        # A farthest site from site 0 is an endpoint. Use its distances to
        # recover the order without reading any of the current maps.
        end = (history != history[:, :1]).sum(0).argmax()
        order = (history != history[:, [end]]).sum(0).argsort()
        for regime, maps in enumerate(states):
            code = np.zeros(64, int)
            seen = []
            for start, stop in ((0, 3), (3, 6), (6, 8)):
                batch = self.inputs["ranks"][code, start:stop]
                seen.append(batch)
                replies = np.take_along_axis(maps, order[batch], axis=1)
                code += replies @ (1 << np.arange(7 - start, 7 - stop, -1))
            eq(np.concatenate(seen, axis=1), self.inputs["ranks"][code])
            if regime == 0:
                self.assertEqual(len(np.unique(code)), 64)
                eq(self.candidate[code, 1], maps[:, order])

    def test_rejects_leakage_and_perturbed_probabilities(self):
        for start in (0, 3, 6):
            # Swapping two zero replies preserves the addressed set and all
            # probabilities but changes the batch for just one future suffix.
            ranks = self.inputs["ranks"].copy()
            ranks[0, start : start + 2] = ranks[0, start : start + 2][::-1]
            with self.subTest(start=start), self.assertRaises(ValueError):
                verify(**(self.inputs | {"ranks": ranks}))
        bits = self.inputs["bits"].copy()
        bits[[0, 1]] = bits[[1, 0]]
        like = self.inputs["likelihood"].copy()
        like[[0, -1], 2] += [1e-5, -1e-5]
        post = self.inputs["posterior"].copy()
        missing = np.setdiff1d(np.arange(32), self.inputs["ranks"][0])[0]
        post[0, missing] = 0.5 * (post[0, missing] + 1)
        for key, bad in (("bits", bits), ("likelihood", like), ("posterior", post)):
            with self.subTest(key=key), self.assertRaises((ValueError, AssertionError)):
                verify(**(self.inputs | {key: bad}))
