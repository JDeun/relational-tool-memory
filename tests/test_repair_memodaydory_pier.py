"""Off-grid verification including what happens when a group vanishes."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_pier as p


@unittest.skipIf(torch is None, "requires torch")
class Pier(unittest.TestCase):
    def test_off_grid(self):
        self.assertTrue(p.audit(45, 7)["passed"])

    def test_erase(self):
        e = p.Example(482, 3)
        e.raw[:, 0, 4:] = 0
        e.prepare()
        delta = -e.raw[:, 0, :4]
        torch.testing.assert_close(e.full(delta), e.folded(delta), rtol=0, atol=1e-10)

    def test_no_gate(self):
        e = p.Example(315, 5)
        e.gate[:, 0] = 0
        e.prepare()
        self.assertTrue(p.same(e.folded(e.change), e.folded(-e.change)))
        self.assertTrue(p.same(e.full(e.change), e.full(-e.change)))
