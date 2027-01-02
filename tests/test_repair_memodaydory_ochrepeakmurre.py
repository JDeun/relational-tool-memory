import unittest

import rtm_repair_memodaydory_ochrepeakmurre as m
import torch


class TestDetail(unittest.TestCase):
    def test_signbit(self):
        x = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        x[0, 0, 0] = x.new_tensor([0.75, 0.25])
        u = x.clone()
        u[0, 0, 0] = 0.5
        tag = m.prev.contrast481(m.flatten481(x), m.flatten481(u))
        h = m.unfold481(tag, x)
        m.prev.close(h[0, 0, 0], x.new_tensor([0.2, -1 / 3]))
        m.prev.close(m.prev.wires481(x), m.prev.wires481(u))
        self.assertAlmostEqual(float((x * h).sum()), 1 / 15)
        self.assertAlmostEqual(
            float((x * (1.0 + 0.25 * (h - (x * h).sum())))[0, 0, 0, 0]), 31 / 40
        )
        weights = x.new_zeros((1, 10, 4))
        weights[:, :, 0] = 1.0
        prep = (None, weights, None, x.new_ones((1, 10)))
        tag2 = m.carry_b481(
            tag,
            None,
            x.flip(-1),
            (x, None, None, None),
            torch.ones_like(x),
            prep,
            x.new_ones(1),
            False,
        )
        m.prev.close(m.unfold481(tag2, x), h.flip(-1))

    def test_run(self):
        data = m.study(range(458366001, 458366002))
        self.assertEqual(data["switch"]["method"], "detail")
        self.assertLess(data["stream_error"], 1.0e-10)
        self.assertEqual(len(data["switch"]["detail_log"][0][0]), 108)
        pred = data["predictions"]
        for i, (at, *_) in enumerate(data["checks"]):
            for name, expected in (
                ("skipfirst", "conditional473"),
                ("pulse", "switch"),
            ):
                p = pred[name + "_b481"][i][at + 1]
                q = pred[expected][i][at + 1]
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
