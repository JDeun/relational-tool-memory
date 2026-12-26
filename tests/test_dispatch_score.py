import unittest
from unittest.mock import patch

import numpy as np
import rtm_dispatch_score as s
import rtm_dispatch_verify as verify


class TestDispatch(unittest.TestCase):
    def test_all_actions(self):
        v = s.plan.report()[1]
        self.assertEqual(verify.verify(v, s.run(v)), 1984)

    def test_no_probe_no_calls(self):
        with patch.object(s.codec, "encode", side_effect=AssertionError):
            self.assertEqual(s.inspect("struct", 2, 0), 0)
            self.assertEqual(s.execute("struct", 1, 3, 3), (3, 0, ""))

    def test_single_conversion_and_silent_failure(self):
        with patch.object(s, "convert", wraps=s.convert) as invoke:
            code, calls, _ = s.execute("datetime", 1, 11, 2)
            self.assertEqual((code, calls), (2, 4))
            invoke.assert_called_once()

    def test_no_retry(self):
        with patch.object(s.codec, "decode", wraps=s.codec.decode) as call:
            code, calls, _ = s.execute("zlib", 1, 11, 2)
            self.assertEqual((code, calls), (1, 2))
            call.assert_called_once()

    def test_no_diagnostic_reuse(self):
        with self.assertRaises(ValueError):
            s.execute("csv", 0, 0, 0)

    def test_unreachable_branch_ties(self):
        v = s.plan.report()[1]
        np.testing.assert_array_equal(v["decisions"][3, ..., 2], 0)
        self.assertTrue((v["decisions"][0] == v["decisions"][4]).all())

    def test_bad_counts(self):
        probe, status = s.plan.assumptions()
        for counts in ([1, 1, 1, 1], [-1, 5, 10, 6], [1, 19]):
            with self.assertRaises(ValueError):
                s.plan.choose(probe, status[0], np.array(counts))
