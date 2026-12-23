"""R9352–55. Check that the eighth observation is spent once and never sees future replies."""

import unittest

import numpy as np
import rtm_repair_memodayprobeagain_audit as audit
import rtm_repair_memodayprobeagain_data as m

eq = np.testing.assert_array_equal
GRID = (128, 6, 3, 3)


class ProbeAgainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = m.read(9352)
        cls.raw = m.read(9353)

    def test_randomized_execution_schedule_and_clocks(self):
        rng = np.random.default_rng(935301)
        eq(self.raw["runOrder"], np.stack([rng.permutation(54) for _ in range(128)]))
        for key in ("wall", "cpu"):
            self.assertEqual(self.raw[key].shape, GRID)
            self.assertEqual(self.raw[key].dtype, np.int64)
            self.assertTrue((self.raw[key] > 0).all())

    def test_eight_public_ranks_and_first_seven_answers(self):
        order = self.raw["order"]
        self.assertEqual(order.shape, (128, 8))
        self.assertEqual(order.dtype, np.int64)
        total, recent = self.bank["totals"].transpose(1, 0, 2)
        old = np.where(total >= recent, 1, -1)
        latest = np.where(recent == 0, old, np.sign(recent))
        priority = np.lexsort(
            (self.bank["tie"], -np.abs(recent), old == latest), axis=-1
        )
        eq(order, priority[:, :8])
        for key, n in (("damage", 8), ("random", 7)):
            rank = self.raw[key]
            self.assertEqual(rank.shape, (128,))
            self.assertEqual(rank.dtype, np.int64)
            self.assertTrue(((rank >= 0) & (rank < n)).all())
        first = self.raw["first"]
        self.assertEqual(first.shape, (128, 6, 3, 32))
        self.assertEqual(first.dtype, np.int8)
        eq(np.count_nonzero(first, axis=-1), 7)
        for i, sites in enumerate(order):
            clean = np.zeros((6, 32), dtype=np.int8)
            clean[:, sites[:7]] = self.bank["truth"][i][:, sites[:7]]
            eq(first[i, :, 0], clean)
            damaged = clean.copy()
            damaged[:, sites[self.raw["damage"][i]]] *= -1
            eq(first[i, :, 1], damaged)
            eq(first[i, :, 2], damaged)

    def test_selection_cannot_see_whether_an_error_will_persist(self):
        first, last = self.raw["first"], self.raw["last"]
        self.assertEqual(last.shape, GRID)
        self.assertEqual(last.dtype, np.int64)
        eq(last[:, :, 1], last[:, :, 2])
        # First seven answers match across some worlds as well as conditions.
        # Those histories must choose the same action under each method.
        for answers, sites in zip(first, last, strict=True):
            choices = {}
            for row, chosen in zip(
                answers.reshape(-1, 32), sites.reshape(-1, 3), strict=True
            ):
                eq(chosen, choices.setdefault(row.tobytes(), chosen))

    def test_common_flag_fixed_budget_and_random_rank(self):
        order, last = self.raw["order"], self.raw["last"]
        eighth = order[:, None, None, 7]
        eq(last[..., 0], np.broadcast_to(eighth, GRID[:-1]))
        repeated = last != eighth[..., None]
        eq(repeated[..., 1], repeated[..., 2])
        self.assertTrue(repeated.any())
        self.assertTrue((~repeated[..., 1]).any())
        random_site = order[np.arange(128), self.raw["random"]]
        eq(last[..., 1], np.where(repeated[..., 1], random_site[:, None, None], eighth))
        seen = (last[..., None] == order[:, None, None, None, :7]).any(-1)
        eq(seen, repeated)
        # A repeat replaces a prior observation. It must not buy a ninth site.
        eq(np.count_nonzero(self.raw["probe"], axis=-1), 8 - repeated.astype(int))

    def test_target_maximizes_agreement_after_one_omission(self):
        # Project each actual vote onto the two institutional and two learned
        # groups. Subtract that site's contribution to simulate its omission.
        institution = np.arange(32) < 16
        for i, (total, recent) in enumerate(self.bank["totals"]):
            group = self.raw["group"][i]
            masks = np.stack((institution, ~institution, group, ~group), axis=1)
            old = np.where(total >= recent, 1, -1)
            votes = self.raw["first"][i] * np.sign(recent) * (np.sign(recent) != old)
            margins = votes @ masks
            ranked = self.raw["order"][i]
            best = np.abs(margins).reshape(6, 3, 2, 2).sum(-1).max(-1)
            selected = np.full((6, 3), ranked[7])
            for site in ranked[:7]:
                without = margins - votes[..., site, None] * masks[site]
                confidence = np.abs(without).reshape(6, 3, 2, 2).sum(-1).max(-1)
                # Strict improvement leaves the earliest tied candidate in place.
                selected[confidence > best] = site
                best = np.maximum(confidence, best)
            eq(self.raw["last"][i, :, :, 2], selected)

    def test_transient_error_disappears_only_on_second_visit(self):
        probe = self.raw["probe"]
        sign = self.raw["sign"]
        for array in (probe, sign):
            self.assertEqual(array.shape, (*GRID, 32))
            self.assertEqual(array.dtype, np.int8)
        eq(np.abs(sign), 1)
        eq(sign[probe != 0], probe[probe != 0])
        last = self.raw["last"]
        truth = self.bank["truth"]
        order = self.raw["order"]
        damaged = order[np.arange(128), self.raw["damage"]]
        eq(self.raw["damage"], np.random.default_rng(935302).integers(8, size=128))
        eq(self.raw["random"], np.random.default_rng(935303).integers(7, size=128))
        for condition, method in np.ndindex(3, 3):
            address = last[:, :, condition, method]
            prior = self.raw["first"][:, :, condition]
            reply = np.take_along_axis(truth, address[..., None], axis=-1)
            previous = np.take_along_axis(prior, address[..., None], axis=-1)
            if condition:
                faulty = address == damaged[:, None]
                if condition == 1:
                    faulty &= previous[..., 0] == 0
                reply[faulty] *= -1
            expected = prior.copy()
            np.put_along_axis(expected, address[..., None], reply, axis=-1)
            eq(probe[:, :, condition, method], expected)
        # No repeat is possible under the always-new strategy.
        eq(probe[:, :, 1, 0], probe[:, :, 2, 0])
        eq(sign[:, :, 1, 0], sign[:, :, 2, 0])

    def test_audit_rejects_a_stale_answer_after_a_successful_reread(self):
        audit.check(self.bank, self.raw)
        order = self.raw["order"]
        fault = order[np.arange(128), self.raw["damage"]]
        last = self.raw["last"][:, :, 1]
        repeated_fault = (last == fault[:, None, None]) & (
            last != order[:, None, None, 7]
        )
        self.assertTrue(repeated_fault.any())
        i, world, method = np.argwhere(repeated_fault)[0]
        address = fault[i]
        stale = self.raw["first"][i, world, 1, address]
        tampered = self.raw["probe"].copy()
        self.assertEqual(tampered[i, world, 1, method, address], -stale)
        self.assertEqual(tampered[i, world, 2, method, address], stale)
        tampered[i, world, 1, method, address] = stale
        with self.assertRaises(AssertionError):
            audit.check(self.bank, self.raw | {"probe": tampered})

    def test_equal_observations_have_equal_source_and_model_decisions(self):
        hits = m.read(9354)["hits"]
        self.assertEqual(hits.shape, (*GRID, 2, 7))
        self.assertTrue(((0 <= hits) & (hits <= 512)).all())
        eq(hits[:, :, 1, 0], hits[:, :, 2, 0])
        eq(hits[..., 1], np.broadcast_to(hits[:, :, :1, :1, :, 1], hits[..., 1].shape))
        for a, b in ((0, 1), (1, 2), (0, 2)):
            same = self.raw["last"][..., a] == self.raw["last"][..., b]
            eq(self.raw["probe"][..., a, :][same], self.raw["probe"][..., b, :][same])
            eq(self.raw["sign"][..., a, :][same], self.raw["sign"][..., b, :][same])
            eq(hits[..., a, :, :][same], hits[..., b, :, :][same])
        self.assertTrue(m.read(9355)["reproduced"])
