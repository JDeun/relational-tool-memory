import unittest

import numpy as np
import rtm_repair_memodaydory_claretprion as m


class Probes(unittest.TestCase):
    def test_response(self):
        rng = np.random.default_rng(100399001)
        net, _rho = m.train(rng)
        dev, _obs = m.draw(rng, 96, m.links(rng), 3)
        e = m.start(rng, dev)
        rec = m.z.execute(dev, e, e.j)
        _q, lik = m.extract(net, e, rec)
        self.assertEqual(set(rec.z), {-1, 0, 1})
        self.assertTrue(np.all(lik > 0))
        with self.assertRaises(AssertionError):
            m.extract(net, rec, rec)

    def test_joint(self):
        rng = np.random.default_rng(100399002)
        w = rng.dirichlet(np.ones(81), 16)
        x, _ = m.features(w, 0.72)
        bits = m.c.drawsign(rng, (16, 4))
        tab = m.t.tables(m.f.kernel(0.72), w, bits)
        mu = np.tanh(x[:, :, 0])
        np.testing.assert_allclose(
            tab @ m.PRODUCT, (m.ring(mu) + x[:, :, 1]) * m.ring(bits), atol=1e-12
        )
        np.testing.assert_allclose(
            m.read(m.write(x, (1, 0)), bits), m.b.probs(mu * bits), atol=1e-12
        )

    def test_grid(self):
        rng = np.random.default_rng(100399003)
        _, _, base, _ = m.b.i.j.r.init(100399004)
        net, rho = m.train(rng)
        system = (
            base,
            None,
            m.b.vec(
                rng.normal(
                    size=(
                        m.l.extended(rng, m.c.drawsign(rng, (1, 4)), 8)[0].shape[-1],
                        4,
                    )
                )
            ),
            net,
            rho,
            m.f.kernel(rho),
            m.links(rng),
        )
        data = m.work(system, rng, [(0, 2), (3, 1)])
        params = m.grid(data)
        self.assertIn(params["memory"], m.GRID)
        self.assertEqual(len(m.TEMP), 27)
