import unittest

import numpy as np
import rtm_repair_memodaydory_sprucelark as s


class Proposed(unittest.TestCase):
    def test_prior(self):
        forms = np.array(list(s.m.forms(s.m.atoms(5))))[1:]
        self.assertTrue(np.allclose(s.priors(forms, s.bank(5)).sum(1), 1))

    def test_response(self):
        rng = np.random.default_rng(8027105)
        for e in s.TEST:
            fields, key = s.scene(rng, e)
            _n, t, scan, tests, _, _ = fields
            self.assertFalse(set(t) & set(np.r_[scan, tests]))
            rules, code, resp, _ = s.identify(fields)
            (j,) = np.flatnonzero((rules == key[2]).all(1))
            self.assertEqual(code[j], key[0])
            self.assertTrue(np.array_equal(resp[j], key[1]))
            _, arms, _ = s.analyze(fields, e[1:])
            for z in arms.values():
                self.assertTrue(np.allclose(z.sum((1, 2)), 1))
            s.evaluate(arms, key)
