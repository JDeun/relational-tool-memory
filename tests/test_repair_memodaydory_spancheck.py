"""Small private fixtures for replaying contiguous GDP write suppressions."""

import json
import math
import unittest
from unittest.mock import Mock

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_model import parallel, recurrent
    from rtm_repair_memodaydory_spancheck import replay, verify


def private_inputs(dtype):
    def rows(shape, offset):
        phase = torch.linspace(-2, 3, math.prod(shape), dtype=dtype)
        return (phase * 3 + offset).sin().reshape(shape)

    # Two query heads drive six value heads, with three updates per step.
    return (
        rows((2, 4, 2, 5), 0.4).transpose(-1, -2).contiguous().transpose(-1, -2),
        rows((2, 4, 3, 2, 5), 1.25),
        rows((2, 4, 3, 6, 3), 0.3),
        -0.29 + 0.28 * rows((2, 4, 6), 2.4),
        0.48 + 0.38 * rows((2, 4, 3, 6), 2.9),
    )


WINDOWS = ((2, 4), (4, 4), (0, 1), (0, 4), (1, 3), (0, 0), (2, 3))


def one_at_a_time(inputs):
    q, k, v, g, weight = inputs
    results = []
    for left, right in WINDOWS:
        factors = weight.new_tensor(
            [int(i < left or i >= right) for i in range(q.size(1))]
        )
        batch = recurrent(q, k, v, g, weight * factors[None, :, None, None])
        results.append(batch[:, -1])
    return torch.stack(results, dim=1)


@unittest.skipIf(torch is None, "requires torch")
class SpanCheck(unittest.TestCase):
    def test_grouped_heads_unsorted_windows_and_chunk_bound(self):
        inputs = private_inputs(torch.float64)
        copies = [x.clone() for x in inputs]
        expected = one_at_a_time(inputs)
        self.assertEqual(expected.shape, (2, 7, 6, 3))
        self.assertTrue(torch.equal(expected[:, 1], expected[:, 5]))
        self.assertEqual(expected[:, 3].count_nonzero().item(), 0)
        for backend in (recurrent, parallel):
            wrapped = Mock(wraps=backend)
            result = replay(inputs, WINDOWS, backend=wrapped, chunk=3)
            torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
            self.assertEqual(
                [call.args[0].shape[0] for call in wrapped.call_args_list], [6, 6, 2]
            )
            for call in wrapped.call_args_list:
                for x, orig in zip(call.args, inputs, strict=True):
                    self.assertEqual(x.shape[1:], orig.shape[1:])
        for orig, x in zip(copies, inputs, strict=True):
            self.assertTrue(torch.equal(orig, x))

    def test_default_chunk_last_partial_and_empty_intervals(self):
        q = torch.ones((1, 8, 1, 1), dtype=torch.float32)
        inputs = q, q.unsqueeze(2), q.unsqueeze(2), -q.squeeze(-1), q
        windows = tuple((i, j) for i in range(9) for j in range(i, 9))
        call = Mock(wraps=recurrent)
        batched = replay(inputs, windows, backend=call)
        self.assertEqual([c.args[0].shape[0] for c in call.call_args_list], [32, 13])
        torch.testing.assert_close(
            batched, replay(inputs, windows, chunk=1), atol=0, rtol=0
        )
        torch.testing.assert_close(
            batched, replay(inputs, windows, chunk=99), atol=0, rtol=0
        )

    def test_suppressed_tail_keeps_all_three_decay_factors(self):
        q = torch.ones((1, 4, 1, 1), dtype=torch.float64)
        v = q.new_tensor([4.0, 7.0, 9.0, 13.0]).reshape(1, 4, 1, 1, 1)
        inputs = q, q.unsqueeze(2), v, q.new_full((1, 4, 1), -math.log(2)), q
        result = replay(inputs, ((1, 4),))
        self.assertAlmostEqual(result.item(), 4 * 0.5**3 / (1 + 1e-6), places=13)

    def test_verify_errors_and_absolute_cutoffs(self):
        for dtype, limit in ((torch.float64, 1e-9), (torch.float32, 5e-5)):
            inputs = private_inputs(dtype)
            predicted = one_at_a_time(inputs)
            # The fourth window has zero output, so the perturbation is exact.
            predicted[1, 3, 1, 1] = limit
            errors = verify(inputs, WINDOWS, predicted)
            self.assertEqual(set(errors), {"recurrent", "parallel"})
            self.assertTrue(all(type(e) is float for e in errors.values()))
            self.assertEqual(json.loads(json.dumps(errors, allow_nan=False)), errors)
            self.assertEqual(errors["recurrent"], predicted[1, 3, 1, 1].item())
            predicted[1, 3, 1, 1] = limit * 1.01
            with self.assertRaises(ValueError):
                verify(inputs, WINDOWS, predicted)

    def test_invalid_windows_and_chunk(self):
        args = private_inputs(torch.float32)
        for windows in (
            (),
            [(0, 1)],
            ([0, 1],),
            ((0,),),
            ((1, 0),),
            ((0, 1), (0, 1)),
            ((-1, 2),),
            ((4, 5),),
            ((0, 1, 2),),
            ((False, 2),),
            ((1, 3.0),),
        ):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                replay(args, windows)
        for chunk in (True, 0, -1, 3.5, None):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                replay(args, WINDOWS, chunk=chunk)

    def test_wrong_inputs_predictions_and_backend_results(self):
        args = private_inputs(torch.float32)
        truth = one_at_a_time(args)
        for pred in (truth[:, :1], truth.double(), truth + float("inf"), None):
            with self.assertRaises(ValueError):
                verify(args, WINDOWS, pred)
        for bad in (
            args[:-1],
            (args[0].double(), *args[1:]),
            (*args[:4], args[4][:, 1:]),
            (*args[:2], args[2][:, :, :, :5], *args[3:]),
            (*args[:3], args[3] + float("nan"), args[4]),
        ):
            with self.assertRaises(ValueError):
                replay(bad, WINDOWS)
        for out in (truth, truth.double(), None):
            with self.assertRaises(ValueError):
                replay(args, WINDOWS, backend=Mock(return_value=out))

    def test_validate_only_final_read_and_isolate_inputs(self):
        args = private_inputs(torch.float32)
        expected = one_at_a_time(args)
        before = [x.clone() for x in args]

        def mutate(*batch):
            out = recurrent(*batch)
            out[:, :-1] = float("nan")
            for x in batch:
                x.zero_()
            return out

        result = replay(args, WINDOWS, backend=mutate, chunk=2)
        torch.testing.assert_close(result, expected)
        for x, orig in zip(args, before, strict=True):
            self.assertTrue(torch.equal(x, orig))

        def invalid(*batch):
            out = recurrent(*batch)
            out[-1, -1, 0, 0] = float("inf")
            return out

        with self.assertRaises(ValueError):
            replay(args, WINDOWS, backend=invalid)
