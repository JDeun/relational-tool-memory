"""CPU-only replay of the source router on two synthetic SQL worlds."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodayalignment_data as data
import rtm_repair_memodayalignment_extra as extra
import rtm_repair_memodaymigration_data as migration
import torch
from rtm_repair_memodayalignment_run import probabilities, routes
from rtm_repair_memodaycohort_layer import Memory
from torch import nn

eq = np.testing.assert_array_equal


def expected(net, obs, count, flip=False):
    """Construct each address directly from its receipts, independent of Router."""
    actions = obs["actions"]
    shape = (*actions.shape[:-1], 8)
    x = np.zeros((*shape, 5), dtype=np.float32)
    records = obs["history"].reshape(shape[1:] + (2, 3))
    x[..., :2] = np.where(records[..., 2] == records[..., 1], 1, -1)
    x[..., 2] = obs["changed"].reshape(shape[1:])
    signed = np.zeros(shape, dtype=np.int64)
    queries = np.zeros(shape, dtype=np.int64)
    for r, w, g, t in np.ndindex(*actions.shape[:-1], count):
        idx = (r, w, g, actions[r, w, g, t])
        _, b, reply = obs["observed"][r, w, g, t]
        vote = 1 if reply == b else -1
        signed[idx] += -vote if flip and t == 0 else vote
        queries[idx] += 1
    x[..., 3] = queries / 3
    x[..., 4] = signed / 3
    h = x[..., :2].mean(-1) * x[..., 2]
    messages = h * signed
    peer = np.stack(
        [np.delete(messages, i, axis=-1).sum(-1) for i in range(8)], axis=-1
    )
    state = torch.from_numpy(x)
    full = net(state, "full").numpy()
    return net(state, "off").numpy(), full, full + 0.5 * h * peer


class AlignmentRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(227)
            cls.net = Memory().eval().requires_grad_(False)
            cls.obs = data.rollout(migration.design(2, 123, 456, 789))
            cls.ep = {
                "full_" + k: v.numpy().copy() for k, v in cls.net.state_dict().items()
            }
            cls.ep["coefficient"] = np.array(0.5)
            cls.ep["analytical"] = extra.analytical(cls.obs)
            cls.tail = SimpleNamespace(net=nn.Sequential(nn.Linear(2, 4), nn.SiLU()))
            cls.modules = list(cls.tail.net.named_modules())
            cls.weights = {k: v.clone() for k, v in cls.tail.net.state_dict().items()}
            cls.copy = {k: v.copy() for k, v in cls.obs.items()}
            cls.result = routes(cls.tail, cls.obs, cls.ep, "cpu")

    def test_internal_external_and_controls(self):
        logits = self.result["logits"]
        self.assertEqual(logits.shape, (4, 3, 2, 8, 8))
        off, full, aligned = expected(self.net, self.obs, 3)
        for reference, actual in zip(
            (off, full, aligned, aligned), logits, strict=True
        ):
            np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-7)
        eq(logits[2], logits[3])
        self.assertTrue((logits[2] != logits[1]).any())

    def test_sequential_updates_and_first_reply_reversal(self):
        progress = self.result["progress"]
        self.assertEqual(progress.shape, (4, 3, 2, 8, 8))
        for t, state in enumerate(progress):
            reference = expected(self.net, self.obs, t)[2]
            np.testing.assert_allclose(state, reference, rtol=1e-6, atol=1e-7)
        eq(progress[3], self.result["logits"][2])
        counter = self.result["counter"]
        self.assertEqual(counter.shape, (3, 2, 8, 8))
        flipped = expected(self.net, self.obs, 3, flip=True)[2]
        np.testing.assert_allclose(counter, flipped, rtol=1e-6, atol=1e-7)
        self.assertTrue((counter != progress[3]).any())

    def test_probability_order_and_flattening(self):
        logits = self.result["logits"]
        analytic = self.ep["analytical"]
        p = probabilities(logits, analytic)
        self.assertEqual(p.shape, (3, 2, 6, 64))
        for arm, index in ((0, 0), (1, 1), (2, 2), (4, 3)):
            expected = torch.sigmoid(torch.from_numpy(logits[index]).double()).numpy()
            np.testing.assert_allclose(p[:, :, arm], expected.reshape(3, 2, 64))
        eq(p[:, :, 3], analytic[0].reshape(3, 2, 64))
        eq(p[:, :, 5], analytic[1].reshape(3, 2, 64))

    def test_failed_write_cleans_up_and_existing_adapter_is_preserved(self):
        tail = SimpleNamespace(net=nn.Module())
        bad = self.obs | {"actions": self.obs["actions"].copy()}
        bad["actions"][0, 0, 0, 0] = 8
        with self.assertRaises(ValueError):
            routes(tail, bad, self.ep, "cpu")
        self.assertFalse(hasattr(tail.net, "rtm_cohort"))
        existing = nn.Identity()
        tail.net.add_module("rtm_cohort", existing)
        with self.assertRaises(ValueError):
            routes(tail, self.obs, self.ep, "cpu")
        self.assertIs(tail.net.rtm_cohort, existing)

    def test_original_backbone_and_observations_are_restored(self):
        self.assertEqual(list(self.tail.net.named_modules()), self.modules)
        self.assertEqual(self.tail.net.state_dict().keys(), self.weights.keys())
        for key, value in self.weights.items():
            torch.testing.assert_close(
                self.tail.net.state_dict()[key], value, rtol=0, atol=0
            )
        for key, original in self.copy.items():
            eq(self.obs[key], original, err_msg=key)
