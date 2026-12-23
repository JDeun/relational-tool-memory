import unittest

import rtm_repair_memodayflow_layer as flow
import torch
from rtm_repair_memodaypair_layer import Revision


class Causal(unittest.TestCase):
    def test_alignment(self):
        memory = Revision()
        eye = torch.eye(4)
        args = (
            eye[torch.randint(4, (9, 4, 8))],
            eye[torch.randint(4, (9, 8))],
            torch.randint(4, (9, 2)),
            eye[torch.randint(4, (9, 2))],
            torch.randint(4, 8, (9,)),
        )
        torch.nn.init.normal_(memory.match)
        torch.nn.init.normal_(memory.observe)
        code, trace = memory(*args)
        actual = flow.slots(args, trace)
        torch.testing.assert_close(memory.encode(actual), code, rtol=0, atol=0)

    def test_causality(self):
        torch.manual_seed(42)
        net = flow.Flow(12)
        x = torch.randn(3, 12, 4, 11)
        feedback = torch.randint(4, (3, 12))
        feedback[:, 0] = -1
        result, state = net.encode_order(x, feedback)
        self.assertTrue((state[:, 0] == 0).all())
        cut = 7
        prefix = net.encode_order(x[:, :cut], feedback[:, :cut])[0].reshape(3, cut, -1)
        torch.testing.assert_close(result.reshape(3, 12, -1)[:, :cut], prefix)
        other = feedback.clone()
        other[0, cut:] = (other[0, cut:] + 1) % 4
        new = net.encode_order(x, other)[1]
        torch.testing.assert_close(new[1:], state[1:])
        torch.testing.assert_close(new[0, :cut], state[0, :cut])
        self.assertFalse(torch.equal(new[0, cut], state[0, cut]))
        for mode in ("reset", "noFeedback"):
            torch.testing.assert_close(
                net.history(x, other, mode), net.history(x, feedback, mode)
            )
