"""Synthetic, target-free checks of the independent endpoint audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_gaptrace import validate

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_gap_model import paired_gap


def replay(x, plan, enable):
    post = np.where(enable.repeat(2)[:, None], x + plan, x)
    return post, post - x


def simple():
    # A rank-one, unclipped half-gap map with output 1/64 on each first row.
    x = np.tile(np.eye(2, dtype=np.float32), (4, 1))
    x[2, 1] = -0.0
    enable = np.array([True, False, True, True])
    a = np.zeros((3, 4), dtype=np.float32)
    a[0, 0] = 1 / 32
    a[-1] = 1000
    params = a, np.eye(4, 2, dtype=np.float32), np.array([5], dtype=np.float32)
    plan = np.zeros_like(x)
    plan[::2, 0] = enable / 64
    plan[1::2] = -plan[::2]
    gap = np.full(4, np.sqrt(2), dtype=np.float32)
    cap = np.full(4, 0.05, dtype=np.float32)
    return [x, gap, cap, plan, *replay(x, plan, enable), params, enable]


class TraceTests(unittest.TestCase):
    def test_known_write_and_zero(self):
        args = simple()
        self.assertIs(validate(*args, mode="half"), True)
        x, gap, cap, plan, post, early, _, _ = args
        for buf in (x, gap, cap, plan, post, early):
            buf.fill(0)
        plan[1::2] = -0.0
        for mode in ("unit", "soft", "half"):
            self.assertTrue(validate(*args, mode))

    def test_bit_errors(self):
        for field, row, col in (
            (3, 1, 0),
            (3, 3, 1),
            (4, 0, 0),
            (5, 1, 1),
            (4, 2, 1),
            (5, 2, 1),
        ):
            args = simple()
            args[field].view(np.uint32)[row, col] ^= 1 if row == 0 else 1 << 31
            with self.subTest(field=field, row=row), self.assertRaises(ValueError):
                validate(*args, "half")

    def test_self_consistent_forgeries(self):
        for row, value in (
            (0, -1 / 64),
            (0, 0),
            (0, 1 / 32),
            (0, 1),
            (2, 1 / 64),
            (2, -0.0),
        ):
            args = simple()
            x, _, _, plan, _, _, _, enable = args
            plan[row, 0], plan[row + 1, 0] = value, -value
            args[4:6] = replay(x, plan, enable)
            with self.subTest(row=row, value=value), self.assertRaises(ValueError):
                validate(*args, "half")

    def test_bad_inputs(self):
        args = simple()
        a, v, sigma = args[6]
        for i, bad in (
            (0, None),
            (0, args[0][:, :0]),
            (1, args[1] * 1.01),
            (2, args[2] * 0.99),
            (3, args[3].astype(np.float64)),
            (4, args[4][:4]),
            (5, np.full_like(args[5], np.nan)),
            (6, (a, v)),
            (6, (a[:-1], v, sigma)),
            (6, (a, v.T, sigma)),
            (6, (a, v, -sigma)),
            (7, args[7].astype(np.uint8)),
            (7, args[7][:, None]),
            (8, "invalid"),
            (9, 1),
            (9, True),
        ):
            mutated = [*args, "half", False]
            mutated[i] = bad
            with self.subTest(field=i), self.assertRaises(ValueError):
                validate(*mutated)

    @unittest.skipIf(torch is None, "requires torch")
    def test_scaled_torch_reference_and_mutations(self):
        g = torch.Generator().manual_seed(1209)

        def rand(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float32)

        for d in (7, 128, 3072):
            for gain in (1 / 4096, 3):
                x = rand(8, d) * torch.exp2(
                    torch.arange(-4, 4, dtype=torch.float32)[:, None]
                )
                x[2] = 0
                x[4] = x[5]
                x[6] = x[7] * 1.5 + rand(d) * 1e-6
                weights = rand(d + 1, 4) * gain, rand(4, d), torch.tensor([7.0])
                params = tuple(p.numpy() for p in weights)
                for mode in ("soft", "half", "unit"):
                    step, gap, cap = paired_gap(x, weights, mode)
                    for reverse in (False, True):
                        enable = torch.tensor([True, True, True, True])
                        if reverse:
                            enable[0] = False
                        active = enable.repeat_interleave(2)[:, None]
                        plan = step * active
                        if reverse:
                            plan = -plan
                        post = torch.where(active, x + plan, x)
                        trace = [t.numpy() for t in (x, gap, cap, plan, post, post - x)]
                        args = [*trace, params, enable.numpy(), mode, reverse]
                        with self.subTest(d=d, gain=gain, mode=mode, reverse=reverse):
                            self.assertTrue(validate(*args))
                            # Forged positive distance for identical endpoints.
                            args[1] = gap.numpy().copy()
                            args[1][2] = 1e-8
                            with self.assertRaises(ValueError):
                                validate(*args)
                            args[1] = gap.numpy()
                            args[3] = -args[3]
                            args[4:6] = replay(args[0], args[3], args[7])
                            with self.assertRaises(ValueError):
                                validate(*args)


@unittest.skipIf(torch is None, "requires torch")
class ScalarTrace(unittest.TestCase):
    def test_direct_scalar_replay_and_forgeries(self):
        from rtm_repair_memodaydory_gaptrace import validate_scalar

        generator = torch.Generator().manual_seed(980206)

        def draws(*shape):
            return torch.randn(*shape, generator=generator)

        enabled = torch.tensor([True, True, False, True])
        for d in (7, 3072):
            x = draws(8, d)
            x[2:4] = 0
            report = draws(8, d)
            report[0] = report[1]
            base = draws(8)
            for full in (False, True):
                for gain in (1 / 64, 64):
                    w = (
                        draws((1 + int(full)) * d + 1, 1) * gain,
                        torch.ones(1, 1),
                        torch.tensor([1.25]),
                    )
                    delta, gap, cap = paired_gap(x, w, "soft", report if full else None)
                    adjust = delta[:, 0] * enabled.repeat_interleave(2)
                    args = [
                        v.numpy()
                        for v in (base + adjust, base, adjust, x, report, gap, cap)
                    ]
                    args.extend([tuple(v.numpy() for v in w), enabled.numpy()])
                    with self.subTest(d=d, full=full, gain=gain):
                        self.assertTrue(validate_scalar(*args))
                        for k in (0, 2, 3, 5, 6):
                            edit = args.copy()
                            edit[k] = edit[k].copy()
                            edit[k][0] += 1
                            with self.assertRaises(ValueError):
                                validate_scalar(*edit)
                        edit = args.copy()
                        edit[2] = -adjust.numpy()
                        edit[0] = edit[1] + edit[2]
                        with self.assertRaises(ValueError):
                            validate_scalar(*edit)
