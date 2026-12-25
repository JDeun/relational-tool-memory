"""Synthetic cross-fit checks for direct episodic kernels."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_weave_kernel import predict


@unittest.skipIf(torch is None, "requires torch")
class WeaveKernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(984212)
        bits = torch.tensor(
            [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)][:-1],
            dtype=torch.float64,
        )
        idx = torch.rand(192, 7, generator=self.rng).argsort(1)[:, :5]
        self.episode = {
            "x": torch.randn(192, 12, dtype=torch.float64, generator=self.rng),
            "keys": torch.randn(192, 5, 12, dtype=torch.float64, generator=self.rng),
            "opposite": torch.randn(
                192, 5, 12, dtype=torch.float64, generator=self.rng
            ),
            "bits": bits[idx],
            "signs": torch.randint(2, (192, 5, 2), generator=self.rng).double() * 2 - 1,
        }
        self.y = torch.randint(2, (8, 6, 2), generator=self.rng).bool()

    def test_independent_solution(self):
        t = 4
        result = predict(self.episode, self.y, t)
        self.assertEqual(set(result), {"logicKernel", "stateKernel"})
        records = []
        # Construct the features independently from Python lexicographic order.
        for x, keys, other, bits, labels in zip(
            *(self.episode[k] for k in ("x", "keys", "opposite", "bits", "signs")),
            strict=True,
        ):
            row = []
            for i in sorted(range(5), key=lambda i: bits[i].tolist()):
                a, b = labels[i].tolist()
                features = [*bits[i].tolist(), a, b, a * b]
                u, v = keys[i], other[i]
                features.extend(
                    float((p @ q) / (p.norm() * q.norm()))
                    for p, q in ((x, u), (x, v), (u, v))
                )
                row.append(features)
            records.append(row)
        all_rows = torch.tensor(records, dtype=torch.float64)
        train = [i for i in range(192) if i // 24 != t]
        targets = torch.tensor(
            [2 * int(self.y[i // 24, i // 4 % 6, i % 2]) - 1 for i in train],
            dtype=torch.float64,
        )
        for name, width in (("logicKernel", 6), ("stateKernel", 9)):
            values = all_rows[:, :, :width].flatten(1)
            dist = (values[:, None] - values[train][None]).square().mean(-1)
            gram = torch.exp(-dist)
            coefficient = torch.linalg.solve(
                gram[train] + torch.eye(len(train), dtype=torch.float64), targets
            )
            expected = gram[24 * t : 24 * (t + 1)] @ coefficient
            torch.testing.assert_close(result[name], expected, rtol=1e-11, atol=1e-11)

    def test_isolation_and_slot_permutations(self):
        t = 2
        baseline = predict(self.episode, self.y, t)
        edited = self.y.clone()
        edited[t].logical_not_()
        held = predict(self.episode, edited, t)
        idx = torch.rand(192, 5, generator=self.rng).argsort(1)
        shuffled = {
            k: v if k == "x" else v[torch.arange(192)[:, None], idx]
            for k, v in self.episode.items()
        }
        permuted = predict(shuffled, self.y, t)
        flipped = predict(self.episode, ~self.y, t)
        x = self.episode["x"].clone()
        x[24 * t].neg_()
        changed = predict({**self.episode, "x": x}, self.y, t)
        self.assertTrue(
            torch.equal(baseline["stateKernel"][1:], changed["stateKernel"][1:])
        )
        for key, reference in baseline.items():
            self.assertTrue(torch.equal(reference, held[key]))
            self.assertTrue(torch.equal(reference, permuted[key]))
            torch.testing.assert_close(reference, -flipped[key])
        self.assertTrue(torch.equal(baseline["logicKernel"], changed["logicKernel"]))
        self.assertFalse(torch.equal(baseline["stateKernel"], changed["stateKernel"]))

    def test_malformed(self):
        e, y = self.episode, self.y
        for key, v in (
            ("bits", e["bits"][:, 0:1].expand(-1, 5, -1)),
            ("bits", e["bits"] + 1),
            ("signs", e["signs"] * 0.5),
            ("keys", e["keys"][:, :4]),
            ("x", e["x"].float()),
            ("opposite", e["opposite"] + float("nan")),
        ):
            with self.assertRaises(ValueError):
                predict({**e, key: v}, y, 0)
        for args in (
            ({}, y, 0),
            (e, y[:-1], 0),
            (e, y.long(), 0),
            (e, y, True),
            (e, y, -1),
            (e, y, 8),
        ):
            with self.assertRaises(ValueError):
                predict(*args)
