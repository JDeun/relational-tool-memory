"""One hand-constructed example. No WAKE trials."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_pinion as p


class Toy:
    def __init__(self):
        self.w = {
            p.ROOT + "norm.weight": torch.ones(8, dtype=torch.float64),
            p.ROOT + "mixer.up_proj.weight": torch.eye(8, dtype=torch.float64),
            p.ROOT + "mixer.down_proj.weight": torch.eye(8, dtype=torch.float64),
        }

    def norm(self, x):
        return x

    def layer(self, x, index):
        if index == 3:
            return x + torch.relu(x).square()
        if index == 4:
            return x.cumsum(1)
        raise ValueError("Only the two diagnostic layers are available")


@unittest.skipIf(torch is None, "requires torch")
class Pinion(unittest.TestCase):
    def test_small(self):
        net = Toy()
        eye = torch.eye(8, dtype=torch.float64)
        h = torch.stack([eye[0], eye[0], eye[1], eye[2]])
        x = torch.stack([h, h, eye[7].expand_as(h)], dim=1)
        report = p.evaluate(net, x, 2)
        self.assertEqual(report["banks"], [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(report["oneSided"], 1)
        self.assertEqual(report["changes"]["last3"], 0)
        self.assertEqual(report["changes"]["last4"], 2)
        self.assertEqual(report["changes"]["roleSlot"], 2)
        self.assertEqual(report["changes"]["roleRead"], 2)
        self.assertTrue(all(report["checks"].values()))
        self.assertTrue(all(x == 0 for x in report["maxError"].values()))
        self.assertEqual(p.summarize({"toy": report})["total"]["oneSidedSeeds"], 1)
        a, b = p._run(net, x, torch.tensor(report["banks"] * 2), True)[:2]
        torch.testing.assert_close(a[1, 0], eye[0])
        torch.testing.assert_close(a[:, 2], (2 * eye[7]).expand_as(h))
        torch.testing.assert_close(b[0, -1], 4 * eye[0] + 2 * eye[7])
