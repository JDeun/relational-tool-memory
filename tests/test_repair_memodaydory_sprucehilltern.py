import unittest

import numpy as np
import rtm_repair_memodaydory_sprucehilltern as m


class Diagnostic(unittest.TestCase):
    def test_slots_and_edits(self):
        hist = np.zeros((5, 10))
        mem = m.Memory(hist)
        cells = np.arange(6)
        z = np.linspace(-0.9, 0.9, 30).reshape(6, 5)
        block = cells, z
        events = []
        for j in range(4):
            before = mem.mass()
            mem.write(j, block)
            m.close(mem.mass(), m.replay(hist, events + [block]))
            mem.write(j, block, -1)
            m.close(before, mem.mass())
            mem.write(j, block)
            events.append(block)

    def test_projection(self):
        ctx = m.X % 2
        zero = np.zeros(512)
        data = {
            "ctx": ctx,
            "valid": m.APPLY,
            "receipt": (zero, np.ones(512), np.where(ctx, 2.0, 0.25)),
            "sensor": (zero, zero, zero),
        }
        m.close(m.calibrate([data], "receipt"), [0.25, 1.0])
        m.close(m.calibrate([data], "sensor"), [0.0, 0.0])

    def test_sandbox(self):
        seed = 246166001
        trained = m.d.fit_shared(seed)
        k = 1
        model = (trained, m.d.fit_one(seed + 100 * k, k, trained)[1])
        row = m.execute(seed + 70 + 100 * k, k, model, True)
        self.assertEqual(row["receipt"][0].shape, (512, 5))
        self.assertTrue(row["valid"].any())
        report = m.validation(
            seed + 85 + 100 * k,
            k,
            model,
            True,
            np.array([0.1, 0.9]),
            np.array([0.5, 0.5]),
        )
        self.assertEqual(report["edits"], 4)
        self.assertEqual(report["scores"]["direct"][1:], report["scores"]["memory"][1:])

    def test_rounding_boundary(self):
        a = 0.5000000000005
        b = np.nextafter(a, -np.inf)
        self.assertNotEqual(round(float(a) * 1e12), round(float(b) * 1e12))
        m.close(a, b)
