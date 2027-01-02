import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_casewrite_run as run
import torch


class RequestScope(unittest.TestCase):
    def test_body(self):
        for line in ("요청: 문자", "Request: text"):
            sample = f"A. Alpha\nB. Beta\n{line}\nQuestion?\nAnswer:"
            with patch.object(
                run, "_offsets", return_value=[(i, i + 1) for i in range(len(sample))]
            ):
                mask = run.body_mask(None, [sample], torch.zeros((1, len(sample))))[0]
            self.assertEqual(
                "".join(s for s, m in zip(sample, mask, strict=True) if m),
                line.split(": ")[1],
            )

    def test_target_not_exposed(self):
        p = np.full((64, 2), "")
        for wrong in [np.zeros((64, 4)), np.ones((64, 1))]:
            with self.assertRaises(ValueError):
                run.collect(None, None, None, "cpu", p, wrong, object(), "blank")

    def test_required_header(self):
        with self.assertRaises(ValueError):
            run.body_mask(None, ["A\nB\nC\nQ\nAns"], torch.zeros(1, 1))
