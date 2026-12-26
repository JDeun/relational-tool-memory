"""Small deterministic replay fixtures independent of the experiment inputs."""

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
    from rtm_repair_memodaydory_retrocheck import expanded, verify


def private_inputs(dtype, dims=(2, 3, 2, 3, 2, 4, 2)):
    b, t, h, d, m, n, f = dims

    def wave(shape, phase):
        x = torch.arange(math.prod(shape), dtype=dtype)
        return (0.63 * x + phase).cos().reshape(shape)

    return (
        wave((b, t, h, d), 0.5),
        wave((b, t, m, h, d), 1.4),
        wave((b, t, m, n, f), 2.1),
        wave((b, t, n), 1.1) * 0.17 - 0.2,
        wave((b, t, m, n), 1.8) * 0.3 + 0.5,
    )


def serial(inputs):
    q, k, v, decay, beta = inputs
    answers = []
    for gain, factor in ((0, 1), (0.5, 1), (1, -1), (1, 0), (1, 1)):
        by_position = []
        for pos in range(q.size(1)):
            values, weights = v.clone(), beta.clone()
            values[:, pos] *= factor
            weights[:, pos] *= gain
            by_position.append(recurrent(q, k, values, decay, weights)[:, -1])
        answers.append(torch.stack(by_position, 1))
    return torch.stack(answers, 1)


@unittest.skipIf(torch is None, "requires torch")
class RetroCheck(unittest.TestCase):
    def test_grouped_heads_mode_order_and_one_backend_call(self):
        inputs = private_inputs(torch.float64)
        before = [x.clone() for x in inputs]
        expected = serial(inputs)
        self.assertEqual(expected.shape, (2, 5, 3, 4, 2))
        for backend in (recurrent, parallel):
            wrapped = Mock(wraps=backend)
            got = expanded(*inputs, backend=wrapped)
            wrapped.assert_called_once()
            for x, orig in zip(wrapped.call_args.args, before, strict=True):
                self.assertEqual(x.shape, (30, *orig.shape[1:]))
            torch.testing.assert_close(got, expected, rtol=0, atol=1e-12)
        for x, orig in zip(inputs, before, strict=True):
            self.assertTrue(torch.equal(x, orig))

    def test_skip_keeps_decay_and_blank_can_erase(self):
        q = torch.ones((1, 2, 1, 1), dtype=torch.float64)
        k = q.unsqueeze(2)
        v = torch.tensor([2.0, 4.0], dtype=q.dtype).reshape_as(k)
        decay = torch.tensor([0.0, -math.log(2)], dtype=q.dtype).reshape(1, 2, 1)
        beta = torch.ones_like(q)
        final = expanded(q, k, v, decay, beta)[0, :, 1, 0, 0]
        # Scalar key and query normalization contributes a factor r per update.
        r = 1 / (1 + 1e-6)
        skip = r
        blank = r * (1 - r)
        expected = [
            skip,
            (skip + blank + 4 * r) / 2,
            blank - 4 * r,
            blank,
            blank + 4 * r,
        ]
        torch.testing.assert_close(final, q.new_tensor(expected), rtol=0, atol=1e-13)

    def test_json_errors_against_unmodified_replay(self):
        for dtype in (torch.float32, torch.float64):
            args = private_inputs(dtype)
            prediction = serial(args)
            prediction[0, 4, 1, 0, 0] += 1e-5 if dtype == torch.float32 else 1e-10
            orig = recurrent(*args)[:, -1]
            delta = abs((prediction[0, 4, 1, 0, 0] - orig[0, 0, 0]).item())
            self.assertGreater(delta, 0)
            result = verify(args, prediction)
            self.assertEqual(set(result), {"recurrent", "parallel", "restored"})
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
            self.assertTrue(all(type(v) is float for v in result.values()))
            self.assertEqual(result["restored"], delta)
            self.assertEqual(result["recurrent"], delta)

    def test_tolerance_is_absolute(self):
        for dtype, tolerance in ((torch.float32, 5e-5), (torch.float64, 1e-9)):
            args = private_inputs(dtype, (1, 1, 1, 1, 1, 1, 1))
            args[2].zero_()
            expected = torch.zeros((1, 5, 1, 1, 1), dtype=dtype)
            expected[0, 1, 0, 0, 0] = tolerance
            verify(args, expected)
            expected[0, 1, 0, 0, 0] = tolerance * 1.01
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                verify(args, expected)

    def test_invalid_inputs_and_predictions(self):
        args = private_inputs(torch.float64)
        truth = serial(args)
        for i, tensor in enumerate(args):
            bad = tensor.clone()
            bad.reshape(-1)[0] = float("nan")
            for invalid in (bad, tensor.float(), tensor[:, :0]):
                with self.subTest(i=i), self.assertRaises(ValueError):
                    verify((*args[:i], invalid, *args[i + 1 :]), truth)
        with self.assertRaises(ValueError):
            expanded(*private_inputs(torch.float64, (1, 3, 2, 1, 2, 3, 1)))
        with self.assertRaises(ValueError):
            expanded(*(x.half() for x in args))
        for bad in (truth[:, 4], truth.float(), truth + float("inf"), None):
            with self.assertRaises(ValueError):
                verify(args, bad)
        with self.assertRaises(ValueError):
            verify(args[:-1], truth)

    def test_only_last_replay_output_is_checked(self):
        args = private_inputs(torch.float32)
        expected = expanded(*args)

        def unused(*batch):
            out = recurrent(*batch)
            out[:, :-1] = float("nan")
            return out

        def last(*batch):
            out = recurrent(*batch)
            out[0, -1, 0, 0] = float("inf")
            return out

        self.assertTrue(torch.equal(expanded(*args, backend=unused), expected))
        with self.assertRaises(ValueError):
            expanded(*args, backend=last)

    def test_backend_cannot_modify_input_storage(self):
        args = private_inputs(torch.float32, (1, 1, 1, 1, 1, 1, 1))
        copies = [x.clone() for x in args]

        def mutating(*batch):
            out = recurrent(*batch)
            for x in batch:
                x.fill_(0)
            return out

        expanded(*args, backend=mutating)
        for x, before in zip(args, copies, strict=True):
            self.assertTrue(torch.equal(x, before))
