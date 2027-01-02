"""Toy global-pair routing checks after arbitrary endpoint compaction."""

import random
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_cascade_exit import decide


def reference(rows, scores, gate, adjust, final):
    # Exact dyadic toy values let this scalar oracle use a different formula.
    original = dict(zip(rows, scores, strict=True))
    used = original.copy()
    if adjust:
        for row, x in original.items():
            if (row ^ 1) in original:
                used[row] += gate[row // 2] * (x - original[row ^ 1]) / 2
    bits, done, transfer = [], [], []
    for i in rows:
        strong = abs(used[i]) >= 0.25
        peer = used.get(i ^ 1)
        copy = (
            not final
            and not strong
            and peer is not None
            and abs(peer) >= 0.25
            and gate[i // 2] != 0
        )
        transfer.append(copy)
        bits.append((peer > 0) != (gate[i // 2] > 0) if copy else used[i] > 0)
        done.append(final or strong or copy)
    return bits, done, transfer, [used[i] for i in rows]


@unittest.skipIf(torch is None, "requires torch")
class CascadeExit(unittest.TestCase):
    def test_compacted_rows_transfer_and_final(self):
        rows = torch.tensor([0, 3, 4, 5, 6, 7])
        scores = torch.tensor(
            [0.125, -0.125, 0.25, 0.125, 0.5, -1.0], requires_grad=True
        )
        gate = torch.tensor([0.0, 0.0, 0.5, -1.0])
        before = [x.clone() for x in (rows, scores, gate)]
        bits, done, transfer, used = decide(
            rows, scores, gate, adjust=True, final=False
        )
        self.assertEqual(used.tolist(), [0.125, -0.125, 0.28125, 0.09375, -0.25, -0.25])
        self.assertEqual(bits.tolist(), [True, False, True, False, False, False])
        self.assertEqual(done.tolist(), [False, False, True, True, True, True])
        self.assertEqual(transfer.tolist(), [False, False, False, True, False, False])
        self.assertFalse(used.requires_grad)
        b, d, t, u = decide(rows, scores, gate, adjust=True, final=True)
        self.assertTrue(torch.equal(b, used > 0))
        self.assertTrue(d.all())
        self.assertFalse(t.any())
        self.assertTrue(torch.equal(u, used))
        for old, now in zip(before, (rows, scores, gate), strict=True):
            self.assertTrue(torch.equal(old, now))

    def test_no_cross_pair_or_weak_transfers(self):
        weak = torch.nextafter(torch.tensor(0.25), torch.tensor(0.0))
        rows = torch.tensor([1, 2, 4, 5, 6, 7])
        scores = torch.tensor([0.1, 0.5, weak, -weak, 0.0, -0.0])
        gate = torch.tensor([0.0, 0.0, 1.0, -1.0])
        b, d, t, u = decide(rows, scores, gate, adjust=False, final=False)
        self.assertTrue(torch.equal(b, scores > 0))
        self.assertEqual(d.tolist(), [False, True, False, False, False, False])
        self.assertFalse(t.any())
        self.assertTrue(torch.equal(u, scores))

    def test_all_subsets_with_random_binary_scores(self):
        rng = random.Random(1904)
        for mask in range(256):
            rows = [i for i in range(8) if mask & (1 << i)]
            scores = [rng.randint(-10, 10) / 16 for _ in rows]
            gates = [
                rng.choice((-1, -0.5, 0, 0.25, 1))
                if ((2 * j in rows) == (2 * j + 1 in rows))
                else 0
                for j in range(4)
            ]
            dtype = torch.float32 if mask % 2 else torch.float64
            for adjust in (False, True):
                for final in (False, True):
                    actual = decide(
                        torch.tensor(rows, dtype=torch.long),
                        torch.tensor(scores, dtype=dtype),
                        torch.tensor(gates, dtype=dtype),
                        adjust=adjust,
                        final=final,
                    )
                    expected = reference(rows, scores, gates, adjust, final)
                    self.assertEqual(tuple(item.tolist() for item in actual), expected)
                    self.assertEqual(
                        [t.dtype for t in actual], [torch.bool] * 3 + [dtype]
                    )

    def test_singletons_invalid_even_on_final_and_zero_gates_preserve_bits(self):
        for dtype in (torch.float32, torch.float64):
            gate = torch.tensor([0, 0, 0.5, -1], dtype=dtype)
            for row in (4, 5, 6, 7):
                with self.assertRaisesRegex(ValueError, "singleton"):
                    decide(
                        torch.tensor([row]),
                        torch.ones(1, dtype=dtype),
                        gate,
                        adjust=False,
                        final=True,
                    )
            top = torch.finfo(dtype).max
            scores = torch.tensor([top, top, -0.0, 1], dtype=dtype)
            _, _, _, used = decide(
                torch.arange(4), scores, gate, adjust=True, final=False
            )
            self.assertTrue(torch.equal(used, scores))
            self.assertTrue(torch.equal(used.signbit(), scores.signbit()))
            with self.assertRaises(ValueError):
                decide(torch.arange(4, 8), scores, gate, adjust=True, final=False)

    def test_malformed(self):
        rows, scores, gate = torch.arange(2), torch.ones(2), torch.zeros(4)
        for bad in (
            None,
            rows.int(),
            rows[:, None],
            rows.to_sparse(),
            rows - 1,
            rows + 7,
            rows.flip(0),
            rows * 0,
        ):
            with self.assertRaises(ValueError):
                decide(bad, scores, gate, adjust=False, final=False)
        for bad in (
            scores.half(),
            scores[:1],
            scores[:, None],
            scores * torch.inf,
            scores * torch.nan,
        ):
            with self.assertRaises(ValueError):
                decide(rows, bad, gate, adjust=True, final=False)
        for bad in (
            gate[:2],
            gate.double(),
            gate + 1.01,
            gate - 1.01,
            gate + torch.nan,
        ):
            with self.assertRaises(ValueError):
                decide(rows, scores, bad, adjust=True, final=False)
        for adjust, final in ((0, False), (False, None)):
            with self.assertRaises(ValueError):
                decide(rows, scores, gate, adjust=adjust, final=final)
