import unittest
from unittest.mock import patch

import rtm_repair_apibind_run as ap
import rtm_repair_keycopy_run as cp


class Source(unittest.TestCase):
    def test_prior(self):
        with patch.object(cp, "run_pair") as fun:
            cp.run("qwen", "a", "b", "c")
            fun.assert_called_once_with(cp.src, 7399, "qwen", "a", "b", "c", "cuda")

    def test_new(self):
        with patch.object(ap, "run_pair") as fun:
            ap.run("gemma", "a", "b", "c", "cpu")
            fun.assert_called_once_with(ap.src, 7411, "gemma", "a", "b", "c", "cpu")
