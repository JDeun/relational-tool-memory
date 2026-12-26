"""Test inference shortcuts and full-request reconstruction without a checkpoint."""

import unittest
from unittest.mock import patch

import numpy as np
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodaylatency_run as run


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestLatencyReaders(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(8579)
        self.tail = Tail(g)
        a = self.tail.features(g, 0.6)
        b = self.tail.features(g, 1.4)
        self.rec = {k: torch.cat((v, b[k])) for k, v in a.items()}
        self.pairs = torch.randint(0, 8, (128, 2), generator=g)
        self.weights = {
            "model_" + k: torch.randn(*shape, generator=g).numpy()
            for k, shape in (
                ("center", (12,)),
                ("linear", (12,)),
                ("rank", (2, 12)),
                ("internal", (8, 12)),
            )
        }
        self.weights["model_orientation"] = np.array(-1, dtype=np.int64)
        self.readers = run.Readers(self.tail, "model", self.weights, "cpu")

    def test_four_paths_and_replay_counts(self):
        rec, pairs = self.rec, self.pairs
        a, b = ({k: v.chunk(2)[i] for k, v in rec.items()} for i in range(2))
        left, right = pairs.T
        x = a["final"] - b["final"] - self.readers.center
        direct = torch.where(x @ self.readers.linear >= 0, left, right)
        z = a["h"] - b["h"]
        gate = (torch.nn.functional.normalize(z) @ self.readers.rank[0]).tanh()
        proxy = torch.where(gate <= 0, left, right)

        def predict(sub, delta):
            h = sub["h"]
            scale = h.square().mean(1, keepdim=True).sqrt()
            final = self.tail.replay(h + scale * delta, sub["skip"], sub["aux"])
            return self.tail.project(final)

        edit = gate[:, None] * self.readers.rank[1]
        diff = predict(a, edit) - predict(b, -edit)
        copy = torch.where(diff[:, 0] >= diff[:, 1], left, right)
        writer = predict(a, self.readers.internal[copy]).argmax(1)
        for arm, expected in enumerate((direct, writer, copy, proxy)):
            with patch.object(self.tail, "replay", wraps=self.tail.replay) as replay:
                actual = self.readers.decide(arm, (rec, pairs))
                torch.testing.assert_close(actual, expected)
                self.assertEqual(replay.call_count, (0, 3, 2, 0)[arm])
        np.testing.assert_array_equal(self.readers.bytes, [48, 480, 96, 56])
        np.testing.assert_array_equal(self.readers.centers, [48, 0, 0, 0])

    def test_invalid_sign(self):
        self.weights["model_orientation"] = np.array(0)
        with self.assertRaises(ValueError):
            run.Readers(self.tail, "model", self.weights, "cpu")


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestFullRequest(unittest.TestCase):
    def test_both_prompts_and_two_sql_calls_per_order(self):
        import rtm_repair_memodayrank_data as prior

        public, orders = prior.read(8570), prior.read(8571)
        rows = np.arange(256)
        with run.RuleFront(public, orders) as front:
            a, b, pairs = front.fetch(rows, rows % 32)
            self.assertEqual(front.calls, 512)
        np.testing.assert_array_equal(a, public["marked"])
        np.testing.assert_array_equal(b, public["other"])
        np.testing.assert_array_equal(pairs, orders["test"][rows % 32])
