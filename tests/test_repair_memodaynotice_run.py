import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaynotice_run as live
from test_repair_memodayplatform_text import Tokenizer


class Readers(unittest.TestCase):
    def test_boost(self):
        x = np.array([[[8.0, 4.0], [5.0, 2.0]], [[8.0, 3.0], [6.0, 4.0]]])
        self.assertEqual(live.decode(x[:1]), 1)
        self.assertEqual(live.decode(x), 0)
        self.assertEqual(live.decode(x[::-1]), 1)
        self.assertEqual(live.decode(x * 0), 0)
        self.assertEqual(live.decode(x + np.array([1024.0, -10.0])), 0)

    def test_slots(self):
        tok = Tokenizer()
        tail = SimpleNamespace(net=None)
        with patch.object(
            live,
            "prefill",
            side_effect=lambda net, ids, writes, dest: (ids.tolist(), writes),
        ):
            for b in (0, 1):
                for k in ("off", "copy", "explicit"):
                    for pair in (False, True):
                        (lines, writes), n = live.prepare(
                            tail, tok, 0, b, k, pair, "cpu"
                        )
                        order = "BA" if b else "AB"
                        expected = order[: 1 + int(pair)]
                        self.assertEqual(n, len(lines) * len(lines[0]))
                        self.assertEqual(len(lines), len(expected))
                        self.assertEqual(
                            tok.decode([lines[j][p] for j, p in writes]),
                            expected if k == "copy" else "",
                        )
                        self.assertEqual(
                            tok.decode([line[-1] for line in lines]),
                            expected if k == "explicit" else "?" * len(lines),
                        )
