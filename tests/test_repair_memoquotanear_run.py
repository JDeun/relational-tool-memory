import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from rtm_repair_memoquotaact_run import field
from rtm_repair_memoquotanear_run import positions


class Placement(unittest.TestCase):
    def test_field_indices(self):
        e = {
            "positions": torch.arange(2, 6),
            "tokens": torch.zeros((2, 3, 13), dtype=torch.long),
            "keys": torch.ones((2, 5)),
            "laneIDs": torch.arange(2),
            "amountIDs": torch.arange(8),
            "markers": None,
        }
        e["writePositions"] = torch.tensor(positions(e))
        net = lambda **kw: SimpleNamespace(logits=torch.zeros((2, 1, 8)))
        for arm in ("slot", "text", "noProbe", "noJoint", "flipPast", "restore"):
            for choice in (None, torch.tensor([0, 1])):
                with patch(
                    "rtm_repair_memoquotaact_run.edit",
                    return_value=(None, nullcontext()),
                ) as edit:
                    field(net, None, None, e, torch.arange(2), arm, choice)
                    use = edit.call_args.args[4]
                    k = 2 if arm == "text" else 8
                    np.testing.assert_array_equal(
                        use, np.tile(np.arange(k, k + 4), (2, 1))
                    )
        with self.assertRaises(ValueError):
            positions({**e, "tokens": torch.empty((1, 1, 10))})
