"""Toy CPU comparisons for budgeted writes and equal-norm direction controls."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_boundwrite_run as runner
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_model import Dory
    from test_repair_memodaydory_compact import toy


DROP = (4, 5, 6, 10, 11, 12)
REUSE = {13: 12, 14: 12, 15: 4, 16: 5}


def frozen():
    params = {"sigma": np.array([1.75], np.float32)}
    for j in range(1, 13):
        rank = 4 if j % 3 == 0 else 1
        params[f"w{j}"] = np.full((3073 if j in DROP else 6145, rank), j, np.float32)
        params[f"v{j}"] = np.full((rank, 3072 if rank == 4 else 1), -j, np.float32)
    return params


@unittest.skipIf(torch is None, "requires torch")
class BoundWriteTests(unittest.TestCase):
    def test_frozen_parameters_and_shared_maps(self):
        inputs = frozen()
        params = runner.parameters(inputs)
        self.assertEqual(len(params), 17)
        self.assertEqual(set(params), set(runner.ARMS))
        self.assertIsNone(params[runner.ARMS[0]])
        for j, name in enumerate(runner.ARMS[1:], 1):
            source = REUSE.get(j, j)
            w, v, sigma = params[name]
            for tensor, key in ((w, f"w{source}"), (v, f"v{source}"), (sigma, "sigma")):
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertEqual(tensor.device.type, "cpu")
                np.testing.assert_array_equal(tensor.numpy(), inputs[key])
            if j in REUSE:
                for current, original in zip(
                    params[name], params[runner.ARMS[source]], strict=True
                ):
                    self.assertEqual(current.data_ptr(), original.data_ptr())

    def test_parameter_rejections(self):
        params = frozen()
        for key, bad in (
            ("labels", np.zeros(64, np.float32)),
            ("sigma", np.zeros(1, np.float32)),
            ("sigma", np.ones(2, np.float32)),
            ("sigma", np.array([np.inf], np.float32)),
            ("w1", params["w4"]),
            ("w12", params["w9"]),
            ("v3", params["v1"]),
            ("v5", params["v5"].astype(np.float64)),
            ("w10", np.full_like(params["w10"], np.nan)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.parameters({**params, key: bad})
        del params["v8"]
        with self.assertRaises((KeyError, ValueError)):
            runner.parameters(params)

    def test_steer_uses_original_lengths_and_raw_vector_mean(self):
        delta = torch.tensor([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
        before = delta.clone()
        for j, expected in (
            (13, [[1.8, 2.4], [2.4, 3.2]]),
            (14, [[0.0, 3.0], [4.0, 0.0]]),
        ):
            actual = runner.steer(delta, j)
            torch.testing.assert_close(actual[:2], torch.tensor(expected))
            torch.testing.assert_close(actual[2:], torch.zeros_like(actual[2:]))
            torch.testing.assert_close(actual.norm(dim=1), delta.norm(dim=1))
            torch.testing.assert_close(delta, before)
            diagnostics = runner.alignment(delta, actual)
            cosine = [0.6, 0.8, 1.0, 1.0] if j == 13 else [0.0, 0.0, 1.0, 1.0]
            np.testing.assert_allclose(diagnostics["cosine"], cosine, atol=1e-7)
            np.testing.assert_allclose(diagnostics["normError"], 0.0, atol=1e-6)
        with self.assertRaises(ValueError):
            runner.alignment(delta, 2 * delta)
        with self.assertRaises(ValueError):
            runner.steer(delta, 12)
        with self.assertRaises(ValueError):
            runner.steer(delta[:3], 14)
        with self.assertRaises(ValueError):
            runner.steer(torch.tensor([[1.0, 2.0], [-1.0, -2.0]]), 13)
        with self.assertRaises(ValueError):
            runner.steer(torch.tensor([[1.0, 2.0], [0.0, 0.0]]), 14)

    def test_full_cpu_forward_for_all_paths(self):
        cfg, weights, _ = toy(torch.float32)
        net, full = Compact(cfg, weights, chunk=2), Dory(cfg, weights)
        self.enterContext(patch.object(core, "YN", (4, 15)))
        tok = torch.zeros(8, 12, dtype=torch.int64)
        marks = torch.empty(8, 3, dtype=torch.int64)
        for i in range(8):
            ctx, side = divmod(i, 2)
            seq = [1, 3 + ctx, 7, 10 + ctx, 12, 14 + side, *range(16, 17 + ctx)]
            tok[i, : len(seq)] = torch.tensor(seq)
            marks[i] = torch.tensor([len(seq) - 1, 3 if side else 1, 1 if side else 3])
        pos = core.positions(marks)
        x = full.encode(tok)
        z = full.finish(x, 1)
        base = core.margin(full, z, pos)
        bound = 0.05 * x[pos[:2]].norm(dim=1)
        sigma = torch.tensor([1.75])
        rng = torch.Generator(device="cpu").manual_seed(392)
        params = {0: None}
        for j in range(1, 13):
            rank = 4 if j % 3 == 0 else 1
            w = torch.randn(9 if j in DROP else 17, rank, generator=rng)
            # Exercise both untruncated and clipped internal movements.
            w *= 0.001 if j == 3 else 2.0
            if j == 12:
                answer = torch.nn.functional.normalize(x[pos[:2]], dim=1)
                raw = answer @ w[:-1] + w[-1]
                ratios = (bound / raw.norm(dim=1)).sort().values
                w *= ratios[3:5].mean()
            v = torch.eye(8)[:4] if rank == 4 else torch.ones(1, 1)
            params[j] = (w, v, sigma)

        def reference(j):
            if j == 0:
                return base, None
            k = REUSE.get(j, j)
            w, v, s = params[k]
            features = core.features(z if k % 3 == 2 else x, pos)
            if k in DROP:
                features = torch.cat((features[:, :8], features[:, -1:]), dim=1)
            if k % 3:
                raw = (features @ w).ravel()
                if j in (15, 16):
                    raw = 1.5 * raw - 0.5 * raw[torch.arange(8) ^ 1]
                if 7 <= j <= 12:
                    self.assertTrue((raw.abs() > bound * s).any())
                    raw = raw.clamp(-bound * s, bound * s)
                return base + raw, None
            # Internal coefficients already contain the inverse scale.
            delta = (features @ w) @ v
            length = delta.norm(dim=1).minimum(bound)
            original = delta / delta.norm(dim=1, keepdim=True) * length[:, None]
            used = original
            if j in (13, 14):
                self.assertEqual(int((length == bound).sum()), 4)
                reverse = original[torch.arange(8) ^ 1]
                direction = original + reverse if j == 13 else reverse
                used = direction / direction.norm(dim=1, keepdim=True) * length[:, None]
            changed = full.finish(x, 1, state=core.shifted(x, pos, used))
            diag = (original, used) if j in (13, 14) else None
            return core.margin(full, changed, pos), diag

        for j, name in enumerate(runner.ARMS):
            with self.subTest(index=j, name=name):
                expected, diagnostics = reference(j)
                actual, observed = runner.apply(
                    net, tok, marks, name, params[REUSE.get(j, j)]
                )
                torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
                self.assertLess(net.n_unique, net.n_valid)
                self.assertLess(net.n_trimmed, net.n_full)
                if diagnostics is None:
                    self.assertIsNone(observed)
                else:
                    for value, want in zip(observed, diagnostics, strict=True):
                        torch.testing.assert_close(value, want, rtol=3e-5, atol=1e-7)
                    torch.testing.assert_close(
                        observed[0].norm(dim=1), observed[1].norm(dim=1)
                    )
