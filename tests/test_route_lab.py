import unittest

import numpy as np
from route_graph import table
from route_lab import make


class TestDelivery(unittest.TestCase):
    def test_separation(self):
        d = make(484301001, per=16)
        np.testing.assert_array_equal(np.bincount(d.group), np.full(4, 16))
        for old, new, kind, log, targets, probes in zip(
            d.earlier,
            d.current,
            d.group,
            d.log_ids,
            d.task_ids,
            d.probe_ids,
            strict=True,
        ):
            self.assertEqual(int(old ^ new).bit_count(), kind % 2)
            self.assertNotIn(targets[0], log[12:])
            self.assertTrue(34 <= targets[1] < 40)
            self.assertEqual(len({*targets, *probes}), 5)
            self.assertTrue((probes >= 20).all())

    def test_live(self):
        d = make(484301002, per=16)
        i = np.arange(64)
        *_, tasks, probes, fees = d.public()
        np.testing.assert_array_equal(d.deliver(), tasks[i, :, d.current])
        for j in range(3):
            np.testing.assert_array_equal(
                d.probe(np.full(64, j)), probes[i, j, d.current]
            )
        np.testing.assert_array_equal(d.probe(np.full(64, -1)), np.full(64, -1))
        self.assertRaises(ValueError, d.probe, np.full(64, 3))
        self.assertTrue((fees > 0).all())

    def test_correction(self):
        d = make(484301003, per=16)
        changed = d.edit([0])
        np.testing.assert_array_equal(changed.edit([0]).log_values, d.log_values)
        np.testing.assert_array_equal(changed.public()[0][0, 0], ~d.public()[0][0, 0])
        np.testing.assert_array_equal(changed.public()[0][1:], d.public()[0][1:])
        np.testing.assert_array_equal(table()[d.probe_ids], d.public()[3])
