"""R5458–5462. Exercise new transfer code on the previous sealed inputs only."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer as prior
import rtm_carry_online_budget_confirmation_binding as new
import rtm_carry_online_budget_routed_transfer as routed


class Binding(unittest.TestCase):
    def test_frozen_transfer(self):
        with (
            patch.multiple(
                new,
                pred=prior.pred,
                export=prior.export,
                INPUTS=(prior.INPUT, routed.INPUT),
                RESULTS=(prior.RESULT, routed.RESULT),
            ),
            patch.object(new, "versions", side_effect=prior.versions),
        ):
            replica = new.verify()
            self.assertEqual(len(replica), 2)
            for j, src in enumerate((prior, routed)):
                with np.load(src.RESULT) as z:
                    self.assertTrue(np.isfinite(z["scores"]).all())
                self.assertEqual(len(replica[j]), 4)
                for x in replica[j]:
                    self.assertEqual(x.shape[:3], (3, 5, 3))
                    self.assertFalse(x[:, :, 1].any())

    def test_inputs_exclude_labels(self):
        for path in (prior.INPUT, routed.INPUT):
            with np.load(path) as z:
                self.assertEqual(set(z.files), {"x", "weights", "w"})
                self.assertEqual(z["w"].shape, (5, 2, 8, 8))
