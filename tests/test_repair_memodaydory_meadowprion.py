import unittest

import numpy as np
import rtm_repair_memodaydory_meadowprion as m


class Read(unittest.TestCase):
    def test_event(self):
        world = m.c.draw(np.random.default_rng(984881), 32)
        log = m.c.record(world)
        h = m.evidence(log)
        np.testing.assert_array_equal(
            np.abs(h).sum(3), (log.arrived > 0) & (log.action != 3)
        )
        for j in range(4):
            np.testing.assert_allclose(
                m.peer(h)[:, :, j], np.delete(h, j, axis=2).mean(2)
            )

    def test_perfect(self):
        world = m.c.draw(np.random.default_rng(984882), 32)
        f = m.c.query(world)
        z = m.relation(f)
        ans = m.infer(f.side, f.reading, z)
        np.testing.assert_array_equal(ans, world.sensor[:, -1, :, None] * f.result)
        blind = m.infer(f.side, f.reading, z * 0)
        np.testing.assert_array_equal(
            blind[np.arange(32)[:, None], np.arange(4)[None, :], 1 - f.side], 1
        )
