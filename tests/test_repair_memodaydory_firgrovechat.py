import unittest

import rtm_repair_memodaydory_firgrovechat as c


class Router(unittest.TestCase):
    def test_live(self):
        seed = 248566001
        counts = c.a.train(seed)
        net, train = c.fit(seed, counts)
        self.assertEqual(train[0], 768)
        row = c.validate(seed, 7, counts, net)
        self.assertEqual(row["diag"]["revision"], 3)
        self.assertEqual(row["scores"]["memory"], row["scores"]["direct"])

    def test_spans(self):
        seed = 248566001
        keys = []
        stream = c.a.stream

        def spy(seed, stage, purpose):
            keys.append((stage, purpose))
            return stream(seed, stage, purpose)

        from unittest.mock import patch

        with patch.object(c.a, "stream", spy):
            for block in range(5):
                for k in range(8):
                    cut = c.split(seed, block, k)
                    self.assertTrue(8 <= cut <= 16)
                    self.assertEqual(len(list(c.series(seed, block, k))), 24)
        stages = [pair for pair in keys if pair[0] >= 20]
        self.assertEqual(
            sorted(stages), [(s, p) for s in range(20, 100) for p in range(8)]
        )
