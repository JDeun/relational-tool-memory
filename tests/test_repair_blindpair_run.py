import unittest
from unittest.mock import patch

import rtm_repair_blindpair_run as flow


class NewData(unittest.TestCase):
    @patch.object(flow, "run")
    def test_unchanged_intervention(self, fn):
        flow.collect("qwen", "model", "inputs", "dest")
        fn.assert_called_once_with(
            "qwen",
            "model",
            "inputs",
            "dest",
            "cuda",
            source=flow.src,
            base=7153,
            extended=True,
            followon=True,
        )
