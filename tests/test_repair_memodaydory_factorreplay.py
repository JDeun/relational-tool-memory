"""Cross synthetic answers with the existing simulated SQLite history only."""

import json
import unittest
from importlib.util import find_spec

import numpy as np
import rtm_repair_memodaydory_factor as factor
import rtm_repair_memodaydory_route_score as score
from test_repair_memodaydory_route_score import example


@unittest.skipUnless(find_spec("torch"), "route implementation requires torch")
class Integration(unittest.TestCase):
    def test_rank_after_history_and_resource_replay(self):
        raw, _ = example()
        rng = np.random.default_rng(77400412)
        layout = rng.permutation(32).reshape(8, 4)
        codes = rng.permutation(8)[layout // 4]
        english = layout % 2 == 0
        conflict = ((layout // 2) % 2) == (codes // 4)
        yes = np.where(
            conflict[..., None],
            np.arange(2) == codes[..., None] % 2,
            (codes[..., None] // 2) % 2 == 1,
        )
        s = raw["scores"] = rng.normal(size=(14, 8, 4, 2)).astype(np.float32)
        primary = score.evaluate(raw, yes, conflict, english)
        self.assertTrue(
            score.check(raw, yes, conflict, english, raw["order"], primary)[
                "reproduced"
            ]
        )
        score.diagnostics(raw)
        detail = score.detail(
            raw, yes, layout, primary, score.io.ROOT / "rtm-dory2-sentinel-ce0b7ded4"
        )
        self.assertEqual(len(detail["arms"]), 14)
        d = factor.grade(s, factor.project(s), yes, conflict, english, layout)
        self.assertEqual(len(d["auc"]), 11)
        json.dumps([detail, d], allow_nan=False)
