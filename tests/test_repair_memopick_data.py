import json
import unittest

import numpy as np
import rtm_repair_memopick_choice as c
import rtm_repair_memopick_data as d


class Panel(unittest.TestCase):
    def test_mass(self):
        mass = np.array([d.mass(h, b, 0) for h, b in np.ndindex(2, 2)])
        np.testing.assert_allclose(mass.sum(0), 0.5)
        np.testing.assert_allclose(mass.sum(1), [0.35, 0.15, 0.15, 0.35])
        np.testing.assert_allclose(mass[0][::-1], d.mass(0, 0, 1))

    def test_commit(self):
        self.assertEqual(c.io.sha(c.CHOICES), d.BEFORE)
        self.assertEqual(c.CHOICES.read_text(), c.ordering())
        schedule = json.loads(c.CHOICES.read_text())
        schedule[0][0]["observed"][1] = "?"
        with self.assertRaises(ValueError):
            d.capture(c.cases(), schedule)

    def test_records(self):
        z = d.report()[1]
        self.assertEqual(len(set(z["purposes"].flat)), 128)
        self.assertEqual(z["testKey"].shape, (64, 2, 2, 2, 2, 3, 19))
        self.assertEqual(z["trainMass"].shape, (1024, 2))
        self.assertEqual(z["trainKey"].shape, (1024, 3, 19))
        self.assertEqual(z["repairedKey"].shape, (512, 3, 19))
        same = z["runs"][:, 0, 1] == z["runs"][:, 0, 2]
        np.testing.assert_array_equal(same, np.arange(64) % 4 < 2)
        for field in ("testKey", "testText", "support"):
            np.testing.assert_array_equal(z[field][same, :, 0], z[field][same, :, 1])
        np.testing.assert_array_equal(z["choice"][same, 0], z["choice"][same, 1])
        for j in [0, 1]:
            ties = z["runs"][:, 1 + j, 1] == z["runs"][:, 1 + j, 2]
            self.assertEqual(ties.sum(), 16)
            np.testing.assert_array_equal(
                z["testKey"][ties, j, :, 0], z["testKey"][ties, j, :, 1]
            )

    def test_single(self):
        a = [("(2, 2)", "4"), ("(5, 7)", "35")]
        h = d.row(a, ("(8, 3)", "24", "11"), 0)
        q = d.row(a[::-1], ("(8, 3)", "24", "11"), 0)
        np.testing.assert_array_equal(h[1][0], q[1][1])
        np.testing.assert_array_equal(h[1][2], q[1][2])
