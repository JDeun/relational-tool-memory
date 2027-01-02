"""Compare raw slot reconstruction against the input to the Torch encoder."""

import unittest

import numpy as np
from rtm_repair_memodaythird_slots import errors

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodaypair_layer import Revision


@unittest.skipIf(torch is None, "Requires torch")
class ThirdSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(603)
        n = 8192
        order = rng.random((n, 4)).argsort(axis=1)
        selected = np.arange(3)[:, None] == np.arange(n) // 64 % 4
        responses = rng.integers(4, size=(n, 3))
        cls.public = {
            "a": rng.integers(4, size=(n, 4, 8)),
            "h": rng.integers(4, size=(n, 8)),
            "item": rng.integers(4, 8, size=n),
            "probes": order[:, :2],
            "receipts": responses[:, :2],
            "sku": order[:, 2],
            "selected": selected,
        }
        cls.extra = np.where(selected, responses[:, 2], -1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(32)
            net = Revision()
            torch.nn.init.normal_(net.match)
            torch.nn.init.normal_(net.observe)
            cls.pair = {
                "internal_memory_" + k.replace(".", "_"): p.numpy()
                for k, p in net.state_dict().items()
            }
            eye = torch.eye(4)
            a = eye[torch.from_numpy(cls.public["a"])]
            h = eye[torch.from_numpy(cls.public["h"])]
            item = torch.from_numpy(cls.public["item"])
            slots = []
            with net.encode.register_forward_pre_hook(
                lambda _, args: slots.append(args[0])
            ):
                for length in (2, 3):
                    net(
                        a,
                        h,
                        torch.from_numpy(order[:, :length]),
                        eye[torch.from_numpy(responses[:, :length])],
                        item,
                    )
            captured = slots[0].repeat(4, 1, 1, 1)
            for j, mask in enumerate(selected):
                captured[j, mask] = slots[1][mask]
            cls.raw = {"slots": captured.reshape(4, 128, 64, 4, 11).numpy()}

    def test_two_and_three_steps(self):
        drift = errors(self.public, self.extra, self.raw, self.pair)
        self.assertEqual(drift.shape, (4,))
        self.assertTrue((drift < 3e-6).all())

    def test_only_selected_branch_receives_extra(self):
        changed = self.extra.copy()
        changed[1, 64:128] = (changed[1, 64:128] + 1) % 4
        drift = errors(self.public, changed, self.raw, self.pair)
        self.assertGreater(drift[1], 0.01)
        self.assertTrue((drift[[0, 2, 3]] < 3e-6).all())
        changed[0, 64] = 1
        with self.assertRaises(ValueError):
            errors(self.public, changed, self.raw, self.pair)

    def test_report_slot_drift_without_clipping(self):
        slots = self.raw["slots"].copy()
        changed = np.arange(1, 5) * 0.02
        for j, inc in enumerate(changed):
            slots[j, j, 33, j, j] += inc
        drift = errors(self.public, self.extra, {"slots": slots}, self.pair)
        np.testing.assert_allclose(drift, changed, atol=3e-6)

    def test_malformed_inputs(self):
        bad = dict(self.pair)
        bad["internal_memory_revise_weight_hh"] = np.full((24, 8), np.nan)
        with self.assertRaises(ValueError):
            errors(self.public, self.extra, self.raw, bad)
        with self.assertRaises(ValueError):
            errors(
                {**self.public, "sku": self.public["probes"][:, 1]},
                self.extra,
                self.raw,
                self.pair,
            )


if __name__ == "__main__":
    unittest.main()
