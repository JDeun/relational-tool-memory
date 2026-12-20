import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_channels as m
import torch

from rtm_model.memory import RelationMemory


class BindingChannels(unittest.TestCase):
    def setUp(self):
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, before)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8261)
            self.model = RelationMemory().double().eval().requires_grad_(False)
        records = [
            self.model.observation_batch(m.observations(*row))[1:] for row in m.CASES
        ]
        self.inputs = tuple(torch.cat(v) for v in zip(*records, strict=True))
        self.q = torch.tensor(
            [[m.descriptor(row[0], 1)] for row in m.CASES], dtype=torch.float64
        )
        predictions = np.zeros((6, 32))
        predictions[0] = self.model(*self.inputs, self.q).sigmoid().flatten().numpy()
        self.data = {
            "run": np.array(5665),
            "arms": np.array(m.ARMS),
            "seeds": np.array(m.SEEDS),
            "cases": np.array(m.CASES),
            "s1_probabilities": predictions,
            **{
                "s1_grouped_" + k: v.numpy() for k, v in self.model.state_dict().items()
            },
        }

    def test_frozen_replay_and_decoder_inputs(self):
        self.assertEqual(
            m.CASES, tuple(product(range(4), range(2), range(2), range(2)))
        )
        before = torch.get_rng_state()
        model = m.load(self.data, 1)
        experience, relation, logits = m.channels(self.data, 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertFalse(model.training)
        self.assertTrue(all(not x.requires_grad for x in model.parameters()))
        self.assertEqual(experience.shape, (32, 32))
        self.assertEqual(relation.shape, (32, 32))
        self.assertEqual(logits.shape, (32,))
        self.assertEqual(experience.dtype, torch.float64)
        state = self.model.write_state(*self.inputs)
        selected = self.model.select(self.q).softmax(-1) @ state.relations
        torch.testing.assert_close(relation, selected[:, 0])
        ref = self.model.read(torch.cat((self.q[:, 0], experience, relation), -1))
        torch.testing.assert_close(logits, ref[:, 0])
        for i in (0, 14, 31):
            row = m.CASES[i]
            single = m.extract(model, m.observations(*row), m.descriptor(row[0], 1))
            for x, batch in zip(single, (experience, relation, logits), strict=True):
                torch.testing.assert_close(x, batch[i : i + 1], atol=1e-13, rtol=0)

    def test_binding_swap_sham_and_restore(self):
        k = 2
        query = m.descriptor(k, 1)
        original = m.observations(k, 0, 0, 1)
        changed = m.observations(k, 0, 1, 1)
        sham = m.observations(k, 1, 0, 1)
        self.assertEqual([r.group for r in original], ["A", "B", "A", "B", "C"])
        self.assertEqual([r.group for r in changed], ["A", "B", "B", "A", "C"])
        self.model.replace_observations(original)
        before = m.extract(self.model, original, query)
        after = m.extract(self.model, changed, query)
        self.assertTrue(torch.equal(before[0], after[0]))
        self.assertFalse(torch.equal(before[1], after[1]))
        for x, y in zip(before, m.extract(self.model, sham, query), strict=True):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(self.model.revision, 1)
        for row in changed[2:4]:
            self.model.correct(row)
        for x, y in zip(
            after, m.extract(self.model, self.model.observations, query), strict=True
        ):
            self.assertTrue(torch.equal(x, y))
        for row in original[2:4]:
            self.model.correct(row)
        for x, y in zip(
            before, m.extract(self.model, self.model.observations, query), strict=True
        ):
            self.assertTrue(torch.equal(x, y))

    def test_retraction_and_hook_cleanup_on_failure(self):
        q = m.descriptor(0, 1)
        records = m.observations(0, 1, 0, 1)
        x, r, _ = m.extract(self.model, (), q)
        self.assertEqual(int(x.count_nonzero() + r.count_nonzero()), 0)
        x, r, _ = m.extract(self.model, records[:2], q)
        self.assertGreater(int(x.count_nonzero()), 0)
        self.assertEqual(int(r.count_nonzero()), 0)
        with (
            patch.object(self.model.read, "forward", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            m.extract(self.model, records, q)
        self.assertFalse(self.model.read._forward_pre_hooks)

    def test_reject_mismatched_keys_reference_and_metadata(self):
        for key in ("arms", "seeds", "cases"):
            with self.assertRaises(ValueError):
                m.channels(self.data | {key: self.data[key][::-1]}, 1)
        with self.assertRaises(ValueError):
            m.channels(self.data | {"s1_grouped_unknown": np.zeros(1)}, 1)
        with self.assertRaises(ValueError):
            m.channels(self.data | {"s1_grouped_key.weight": np.zeros(1)}, 1)
        self.data["s1_probabilities"][0, 7] += 2e-10
        with self.assertRaises(AssertionError):
            m.channels(self.data, 1)


if __name__ == "__main__":
    unittest.main()
