import unittest
from dataclasses import replace
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_profile_writer as m
import torch

from rtm_model.memory import Observation, RelationMemory


def group(name, outcomes, k=0):
    return [
        Observation(f"{name}-{i}", name, m.binding.descriptor(k, cell), bit)
        for i, (cell, bit) in enumerate(outcomes)
    ]


class ProfileWriter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(405)
            cls.frozen = RelationMemory().double().eval().requires_grad_(False)

    def writer(self, mode):
        with torch.random.fork_rng(devices=[]):
            model = m.ProfileMemory(mode).double().eval().requires_grad_(False)
        model.load_state_dict(self.frozen.state_dict())
        return model

    def test_factorial_weighting_and_exact_profiles(self):
        rows = (
            group("north", [(0, 0), (1, 1)])
            + group("west", [(1, 1), (0, 0)] * 3)
            + group("south", [(0, 0), (1, 1), (1, 1)])
            + group("east", [(0, 0), (1, 0)])
            + group("spare", [(0, 0)])
            + group("other", [(0, 0), (1, 1)], k=1)
        )
        self.assertEqual(m.counts(rows).tolist(), [[1, 4], [0, 0]])
        for mode in m.MODES:
            records, _, _, mass, ids = self.writer(mode).observation_batch(
                reversed(rows)
            )
            totals = {}
            keys = {}
            for row, weight, idx in zip(
                records, mass[0].tolist(), ids[0].tolist(), strict=True
            ):
                totals[row.group] = totals.get(row.group, 0) + weight
                keys[row.group] = idx
            for name, total in totals.items():
                scaled = mode in ("weight", "both") and name not in ("spare", "other")
                self.assertAlmostEqual(total, 0.25 if scaled else 1)
            self.assertEqual(keys["north"] == keys["west"], mode in ("pair", "both"))
            self.assertNotEqual(keys["south"], keys["north"])
            self.assertNotEqual(keys["east"], keys["north"])
            self.assertNotEqual(keys["other"], keys["north"])

    def test_ineligible_groups_retain_independent_mass_and_identity(self):
        rows = []
        for name in ("one", "two"):
            rows += group(name, [(0, 1), (0, 0), (1, 0)])
            rows += group(name + "missing", [(1, 0)])
            mixed = group(name + "mixed", [(0, 0), (1, 0)])
            mixed[1] = replace(mixed[1], descriptor=m.binding.descriptor(2, 1))
            rows += mixed
            unsupported = group(name + "other", [(0, 0)])
            rows.append(replace(unsupported[0], descriptor=(1, 0, 0, 0, 0, 1, 1)))
        self.assertEqual(m.counts(rows).sum().item(), 0)
        raw = self.frozen.observation_batch(rows)
        for mode in m.MODES:
            got = self.writer(mode).observation_batch(rows)
            for before, after in zip(raw[1:], got[1:], strict=True):
                self.assertTrue(torch.equal(before, after))

    def test_concordant_invariance_conflict_and_correction(self):
        base = list(m.binding.observations(0, 0, 0, 1))
        added = group("arbitrary", [(0, 0), (1, 0)] * 2)
        rows = base + added
        q = m.binding.descriptor(0, 1)
        original = m.binding.extract(self.frozen, base, q)
        model = self.writer("both")
        model.replace_observations(rows)
        for x, y in zip(original, m.binding.extract(model, rows[::-1], q), strict=True):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=0)
        self.assertEqual(m.counts(rows).tolist(), [[2, 0], [0, 1]])
        model.correct(replace(added[1], rejected=1))
        self.assertEqual(m.counts(model.observations).tolist(), [[1, 0], [0, 1]])
        model.correct(replace(added[3], rejected=1))
        self.assertEqual(m.counts(model.observations).tolist(), [[1, 1], [0, 1]])
        self.assertFalse(
            torch.equal(original[1], m.binding.extract(model, model.observations, q)[1])
        )
        for item in added:
            model.correct(item)
        self.assertEqual(
            model.observations, tuple(sorted(rows, key=lambda row: row.identity))
        )
        for x, y in zip(
            original, m.binding.extract(model, model.observations, q), strict=True
        ):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=0)

    def test_frozen_batch_replay(self):
        records = [m.binding.observations(2, a, 1, 0) for a in (0, 1)]
        queries = [m.binding.descriptor(2, 1)] * 2
        expected = m.binding._read(self.frozen, records, queries, require_support=True)
        with patch.object(m.binding, "load", return_value=self.frozen):
            for mode in m.MODES:
                got = m.read({}, 0, mode, records, queries)
                for x, y in zip(expected, got, strict=True):
                    self.assertTrue(torch.equal(x, y))
            with self.assertRaises(ValueError):
                m.read({}, 0, "both", records, queries[:1])
        with self.assertRaises(ValueError):
            m.ProfileMemory("bad")


if __name__ == "__main__":
    unittest.main()
