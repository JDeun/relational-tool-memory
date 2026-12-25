"""Cross-check the model's paired writes with an independent NumPy calculation."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_mirrorpath_check import verify
    from rtm_repair_memodaydory_mirrorpath_model import MirrorPath
    from test_repair_memodaydory_equal_model import setup
    from test_repair_memodaydory_isolate_model import batch


@unittest.skipIf(torch is None, "requires torch")
class MirrorCrossCheck(unittest.TestCase):
    @patch.object(core, "YN", (1, 2))
    def test_model_against_numpy(self):
        ids, loc = batch()
        shared = torch.tensor([True, True, False, False])
        enable = torch.tensor([True, False, False, True])
        for dtype in (torch.float32, torch.float64):
            _, old, paths = setup(dtype)
            net = MirrorPath(old.c, old.w)
            for source in ("learned", "gap"):
                for mode in ("original", "reflection", "parallel", "outside"):
                    with self.subTest(dtype=dtype, source=source, mode=mode):
                        output = net.mirror_path(
                            ids, loc, paths["immediate"], shared, enable, source, mode
                        )
                        args = [a.numpy() for a in output[4:]]
                        self.assertTrue(
                            verify(*args, enable.numpy(), mode, net.c["rms_norm_eps"])
                        )
                        args[4] = args[4].copy()
                        args[4][0, 0] += 1
                        with self.assertRaises(ValueError):
                            verify(*args, enable.numpy(), mode, net.c["rms_norm_eps"])
