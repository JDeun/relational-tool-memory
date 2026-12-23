"""Check interpolation before and after a nonlinear read on synthetic CPU data."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodaymix_run as runner


class Reader:
    def history(self, slots, previous, mode):
        if mode == "reset":
            return slots.new_zeros((*previous.shape, 16))
        if mode != "joint":
            raise AssertionError("Unexpected memory intervention")
        # Using the three-receipt slots here would produce a different state.
        return (1 + slots[:, :, 0, 0, None]).expand(-1, -1, 16)

    def encode(self, inputs):
        return inputs[..., [0, 11, 1, 2]]


def _read(net, tail, rec, code, ids):
    # The middle code can choose a day that neither endpoint selects.
    x, history = code[:, 0], code[:, 1]
    return torch.stack(
        [1 - 2 * x, 2 * x - 1, 0.5 - 8 * (x - 0.5) ** 2, -2 - history], dim=-1
    )


@unittest.skipIf(torch is None, "Requires torch")
class TestMixDecision(unittest.TestCase):
    def setUp(self):
        self.slots = torch.zeros(2, 2, 4, 4, 11)
        self.slots[0, ..., 0] = 1
        self.previous = torch.zeros(2, 4, dtype=torch.long)
        self.previous[:, 0] = -1
        self.g = torch.tensor(
            [[0, 0.25, 0.75, 1], [1, 0, 0.25, 0.5]], dtype=torch.float64
        )
        self.w = np.zeros((3, 15))
        self.reliability = torch.tensor(
            [
                [[0, 0.25, 0.5, 1], [0.75, 0.5, 0, 1]],
                [[1, 0.5, 0, 0.25], [0.5, 1, 0, 0.75]],
            ]
        )
        self.echo = torch.tensor([True, True, True, False, True, True, True, False])[
            :, None
        ]
        self.read = self.enterContext(patch.object(runner, "read", side_effect=_read))

    def decide(self, cut=4, **options):
        return runner.decide(
            Reader(),
            None,
            None,
            self.slots[:, :, :cut],
            self.previous[:, :cut],
            torch.zeros_like(self.previous[:, :cut]),
            self.g[:, :cut],
            self.w,
            self.reliability,
            self.echo,
            **options,
        )

    def test_nonlinear_code_mix_and_logit_control(self):
        logits, codes, state = self.decide()
        self.assertEqual((len(logits), len(codes)), (8, 4))
        torch.testing.assert_close(state, torch.ones(8, 16))
        mix, three, two, fixed = codes
        a, b = self.reliability.reshape(2, -1, 1)
        torch.testing.assert_close(mix, a * three + (1 - a) * two)
        torch.testing.assert_close(fixed, b * three + (1 - b) * two)
        torch.testing.assert_close(mix[:, 0], a[:, 0])
        torch.testing.assert_close(fixed[:, 0], b[:, 0])
        for code in codes:
            torch.testing.assert_close(code[:, 1], 1 - self.g.float().ravel())
        torch.testing.assert_close(logits[5], a * logits[1] + (1 - a) * logits[2])
        # At p=.5 the nonlinear reader picks day index 2. Interpolating
        # endpoint logits yields a tie between 0 and 1. Hard picks 1.
        self.assertEqual(logits[0][2].argmax().item(), 2)
        self.assertEqual(logits[5][2].argmax().item(), 0)
        self.assertEqual(logits[7][2].argmax().item(), 1)
        torch.testing.assert_close(logits[6], _read(None, None, None, fixed, None))
        self.assertEqual(logits[6][2].argmax().item(), 0)
        torch.testing.assert_close(
            logits[7], torch.where(a >= 0.5, logits[1], logits[2])
        )

    def test_guard_and_echo_separate_veto_from_agreement(self):
        # Zero learned margin accepts the new day unless the response echoes.
        z, _, _ = self.decide()
        echo_choice = torch.where(self.echo, z[2], z[1])
        torch.testing.assert_close(z[3], echo_choice)
        torch.testing.assert_close(z[4], echo_choice)
        self.w[0, 0] = -1
        veto, _, _ = self.decide()
        torch.testing.assert_close(veto[3], z[2])
        torch.testing.assert_close(veto[4], echo_choice)
        # If both days agree, a negative learned score cannot veto a fresh reply.
        self.slots[0, ..., 0] = 0.1
        agree, _, _ = self.decide()
        torch.testing.assert_close(agree[1].argmax(1), agree[2].argmax(1))
        self.assertFalse(torch.equal(agree[1], agree[2]))
        torch.testing.assert_close(agree[3], torch.where(self.echo, agree[2], agree[1]))

    def test_reset_and_prefix_per_stream(self):
        z, code, _ = self.decide()
        reset, empty, state = self.decide(reset=True)
        self.assertEqual((len(reset), len(empty)), (3, 4))
        self.assertFalse(state.any())
        for i, x in enumerate(empty):
            self.assertFalse(x[:, 1].any())
            torch.testing.assert_close(x[:, 0], code[i][:, 0])
        self.assertFalse(torch.equal(reset[0], z[0]))
        self.read.reset_mock()
        prefix, mix = self.decide(cut=2, diagnostic=True)
        self.read.assert_called_once()
        torch.testing.assert_close(prefix, z[0][[0, 1, 4, 5]])
        torch.testing.assert_close(mix, code[0][[0, 1, 4, 5]])
        self.reliability[:, :, 2:] = 0
        self.slots[:, :, 2:] = -2
        again, code_again = self.decide(cut=2, diagnostic=True)
        torch.testing.assert_close(again, prefix)
        torch.testing.assert_close(code_again, mix)

    def test_identical_branches_stay_identical(self):
        self.slots[0].copy_(self.slots[1])
        logits, codes, _ = self.decide()
        for values in (logits, codes):
            for x in values[1:]:
                torch.testing.assert_close(x, values[0], atol=0, rtol=0)
