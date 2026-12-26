"""Probe toy GDP states with basis queries and zero continuation writes."""

import json
import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_resumecheck as check
    from rtm_repair_memodaydory_model import recurrent


def toy(dtype):
    # Four past tokens and three continuation tokens. Query width and value
    # width differ, and each key head feeds two value heads.
    def wave(shape, phase):
        x = torch.arange(math.prod(shape), dtype=dtype)
        return (x * 0.19 + phase).sin().reshape(shape)

    q = wave((2, 7, 2, 3), 0.7)
    k = wave((2, 7, 3, 2, 3), -1.1)
    v = wave((2, 7, 3, 4, 2), 1.7)
    g = wave((2, 7, 4), -0.3) * 0.04 - 0.09
    beta = wave((2, 7, 3, 4), 0.25) * 0.36 + 0.4
    replacement = wave((2, 4, 3, 4, 2), -0.55)
    positions = (3, 0, 2, 1)
    cases = [(v, beta)]
    for i in positions:
        skipped = beta.clone()
        skipped[:, i] = 0
        changed = v.clone()
        changed[:, i] = replacement[:, i]
        cases.extend(((v, skipped), (changed, beta)))

    states, reads = [], []
    # Read every key direction at the end of the prefix while holding memory
    # still. Undo query normalization to recover the whole state matrix.
    basis = torch.eye(3, dtype=dtype)[None, :, None, :].expand(2, 3, 2, 3)
    probe = torch.cat((q[:, :4], basis), dim=1)
    still = g.clone()
    still[:, 4:] = 0
    for values, weights in cases:
        reads.append(recurrent(q, k, values, g, weights)[:, 4:])
        frozen = weights.clone()
        frozen[:, 4:] = 0
        columns = recurrent(probe, k, values, still, frozen)[:, 4:]
        states.append(columns.transpose(1, 2) * math.sqrt(3 * (1 + 1e-6)))
    return (
        (q, k, v, g, beta),
        replacement,
        positions,
        torch.stack(states, 1),
        torch.stack(reads, 1),
    )


@unittest.skipIf(torch is None, "requires torch")
class ResumeCheck(unittest.TestCase):
    def test_two_sequences_all_positions_and_three_new_reads(self):
        for dtype in (torch.float64, torch.float32):
            args = toy(dtype)
            inputs, replacement, _, states, reads = args
            tensors = (*inputs, replacement, states, reads)
            copies = [x.clone() for x in tensors]
            report = check.verify(*args)
            self.assertEqual(set(report), {"state", "read", "parallel"})
            self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
            self.assertTrue(all(type(e) is float for e in report.values()))
            for x, y in zip(tensors, copies, strict=True):
                self.assertTrue(torch.equal(x, y))

    def test_check_state_even_when_continuation_sees_nothing(self):
        inputs, repl, positions, states, reads = toy(torch.float64)
        inputs[0][:, 4:] = 0
        reads.zero_()
        check.verify(inputs, repl, positions, states, reads)
        states[1, 8, 3, 2, 1] += 0.01
        with self.assertRaisesRegex(ValueError, "state"):
            check.verify(inputs, repl, positions, states, reads)

    def test_check_all_read_positions_and_independent_solver(self):
        inputs, repl, positions, states, reads = toy(torch.float64)
        for t in range(3):
            changed = reads.clone()
            changed[0, t, t, 1, 0] += 0.01
            with self.subTest(t=t), self.assertRaisesRegex(ValueError, "read"):
                check.verify(inputs, repl, positions, states, changed)
        with (
            patch.object(
                check, "parallel", return_value=reads.new_zeros((16, 7, 4, 2))
            ),
            self.assertRaisesRegex(ValueError, "parallel"),
        ):
            check.verify(inputs, repl, positions, states, reads)

    def test_reject_reordered_edit_pairs(self):
        inputs, repl, positions, states, reads = toy(torch.float32)
        states[:, [1, 2]] = states[:, [2, 1]]
        with self.assertRaisesRegex(ValueError, "state"):
            check.verify(inputs, repl, positions, states, reads)

    def test_absolute_boundary_on_zero_state(self):
        for dtype, limit in ((torch.float32, 5e-5), (torch.float64, 1e-9)):
            inputs, repl, positions, states, reads = toy(dtype)
            for x in (inputs[2], repl, states, reads):
                x.zero_()
            states[:, -1] = limit
            reads[:, 0] = limit
            report = check.verify(inputs, repl, positions, states, reads)
            self.assertEqual(list(report.values()), [float(reads[0, 0, 0, 0, 0])] * 3)
            reads[:, 0] *= 1.01
            with self.assertRaisesRegex(ValueError, "read"):
                check.verify(inputs, repl, positions, states, reads)

    def test_invalid_tensors_and_positions(self):
        args = toy(torch.float64)
        for i in (1, 3, 4):
            x = args[i]
            for invalid in (x[:, :-1], x.float(), x + float("inf")):
                with self.subTest(i=i), self.assertRaises(ValueError):
                    check.verify(*args[:i], invalid, *args[i + 1 :])
        for bad in (
            (0, 1, -1, 3),
            (4, 0, 2, 1),
            (3, False, 2, 1),
            [3, 0, 2, 1],
            (3.0, 0, 2, 1),
        ):
            with self.subTest(positions=bad), self.assertRaises(ValueError):
                check.verify(*args[:2], bad, *args[3:])
        q, k, v, g, beta = args[0]
        for bad in (
            (q, k, v, g),
            (q, k, v, g, beta.float()),
            (q, k, v, g + float("nan"), beta),
            (q, k[:, :, :2], v[:, :, :2], g, beta[:, :, :2]),
        ):
            with self.assertRaises(ValueError):
                check.verify(bad, *args[1:])
