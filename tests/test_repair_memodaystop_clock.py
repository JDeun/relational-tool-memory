"""Optional rereads at a strict gain threshold, using a synthetic CPU decoder."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_repair_memodayjoule_clock import _run_once
from test_repair_memodayrank_layer import Tail, torch

if torch is not None:
    import rtm_repair_memodaystop_clock as clock
    from rtm_repair_memodaycontext_sql import candidates, generate


@unittest.skipIf(torch is None, "Requires PyTorch")
class OptionalReadTest(unittest.TestCase):
    def test_boundaries_ties_and_group_shapes(self):
        higher = np.nextafter(0.30, 1.0)
        scores = torch.tensor(
            [
                [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
                [0.3, 0.1, higher, -1.0, 0.3, 0.0, 0.0, 0.0],
                [0.6, 0.1, 0.6, 0.6, 1.1, 0.6, 0.6, -1.0],
                [-1, -2, -1, -3, -2, -1, -3, -1],
            ],
            dtype=torch.double,
        )
        expected = torch.zeros_like(scores, dtype=torch.bool)
        expected[1, 2] = True
        expected[2, [0, 4]] = True
        fixed = expected.clone()
        fixed[0, :2] = True
        fixed[1, 0] = True
        fixed[3, [0, 2]] = True
        for shape in ((8,), (32,), (4, 8), (2, 16), (3, 2, 256)):
            n = int(np.prod(shape))

            def batch(a, n=n, shape=shape):
                return a.reshape(-1).repeat((n + 31) // 32)[:n].reshape(shape)

            for budget, ref in ((False, expected), (True, fixed)):
                torch.testing.assert_close(
                    clock.select(batch(scores), fixed=budget), batch(ref)
                )

    def test_reject_incomplete_groups_and_wrong_precision(self):
        for x in (
            torch.ones(8),
            torch.zeros((), dtype=torch.double),
            torch.zeros(2, 4, dtype=torch.double),
            torch.zeros(0, dtype=torch.double),
        ):
            with self.assertRaises(ValueError):
                clock.select(x)

    def test_optional_work_preserves_internal_write_and_sql(self):
        rng = torch.Generator().manual_seed(8614)
        tail = Tail(rng)
        d = tail.width
        rec = tail.features(rng, 1.0)
        first = {"internal": torch.zeros(2, d), "linearF": torch.ones(d)}
        both = {
            "rank": torch.zeros(2, d),
            "linearF": torch.ones(d),
            "internal": torch.zeros(8, d),
        }
        means = {"h": torch.zeros(d), "final": torch.zeros(d)}
        gain = {
            "center": torch.zeros(2, d, dtype=torch.double),
            "direct": torch.zeros(2 * d, dtype=torch.double),
            "intercept": torch.tensor(-1, dtype=torch.double),
        }
        ledger = generate(8614, 32)
        episodes = {"test_" + k: v for k, v in ledger.items()}
        public = {
            "prompts": [
                f"{i} Alto keeps terms. Bello resets. Days to Alto?" for i in range(256)
            ],
            "places": [("Alto", "Bello")] * 256,
        }

        def tokenizer(text, add_special_tokens):
            i, rest = text.split(" ", 1)
            index = int(i) + 256 * rest.startswith("Other Region")
            return SimpleNamespace(input_ids=[index])

        reads = []

        def collect(tokens):
            ids = tokens[:, 0]
            reads.append(ids.tolist())
            result = {k: v[ids % 128] for k, v in rec.items()}
            result["h"][:, 0] = ids
            return result

        tail.collect = collect

        def priority(states, margin, gain, reader):
            batch = int(states["h"][0, 0]) // 8
            count = (batch + reader) % 3
            scores = torch.full((8,), 0.3, dtype=torch.double)
            scores[[6, 1][:count]] = 0.9
            return scores

        def write(tail, states, weights, day, mode):
            # A distinct answer allows checking the write even for zero rereads.
            return torch.nn.functional.one_hot((day + 1) % 8, 8), None

        with (
            patch.object(clock, "measure", _run_once),
            patch.object(clock, "priority", priority),
            patch.object(clock.scope, "write", side_effect=write) as writer,
            patch.object(clock, "_encode", wraps=clock._encode) as encode,
        ):
            out = clock.benchmark(
                tail,
                tokenizer,
                public,
                episodes,
                first,
                means,
                both,
                means,
                "cpu",
                gain,
            )
            self.assertEqual(writer.call_count, 72)
            self.assertEqual(encode.call_count, len(reads))
            self.assertTrue(all(call.args[2] for call in encode.call_args_list))

        batches = np.arange(32)
        counts = np.stack(
            [batches % 3, (batches + 2) % 3, batches * 0, batches * 0 + 2], axis=1
        )
        np.testing.assert_array_equal(out["timedMask"].sum(-1), counts)
        np.testing.assert_array_equal(
            out["secondCount"], counts.sum(0) + counts[:4].sum(0)
        )
        np.testing.assert_array_equal(out["tokenCount"], 8 + counts)
        np.testing.assert_array_equal(out["forwards"], 1 + (counts > 0))
        self.assertEqual(int(out["calls"]), 2304)
        pairs = candidates(ledger, ledger["observed"])[out["timedOrder"]]
        np.testing.assert_array_equal(out["timedPred"][:, 2], pairs[:, :, 1])
        for i in range(32):
            for arm, reader in ((0, 0), (1, 2), (3, 0)):
                expected = priority({"h": torch.tensor([[i * 8]])}, None, None, reader)
                selected = clock.select(expected, fixed=arm == 3)
                np.testing.assert_array_equal(
                    out["timedMask"][i, arm], selected.numpy()
                )
        # At 0 calls the internal decision should still invoke the writer.
        zero = np.where(counts[:, 0] == 0)[0]
        rows = (8 * zero[:, None] + np.arange(8)).ravel()
        states = {k: v[rows % 128] for k, v in rec.items()}
        states["h"][:, 0] = torch.as_tensor(rows, dtype=torch.float32)
        original = clock.single.score(
            tail, states, means, first["internal"], "internal"
        )
        personal = (original.numpy() >= 0).reshape(-1, 8)
        day = np.where(personal, pairs[zero, :, 0], pairs[zero, :, 1])
        np.testing.assert_array_equal(out["timedPred"][zero, 0], (day + 1) % 8)
