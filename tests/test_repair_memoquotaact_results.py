"""R8041–8049 archive regression for learned writes and conditional history use."""

import unittest

import numpy as np
import torch
from rtm_prefix_locks import PINS
from rtm_repair_memoquotaact_layer import Memory
from test_repair_memofield_results import get

equal = np.testing.assert_array_equal


@unittest.skipUnless(all(n in PINS for n in range(8041, 8050)), "Awaiting R8041–8049")
class QuotaResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = get(8041)
        cls.raw = get(8042), get(8043)
        cls.policy = get(8044)
        cls.score = get(8045)
        cls.design = get(8047)
        cls.history = get(8048)

    def test_training_and_weights(self):
        d = self.data
        rng = np.random.default_rng(804101)
        schedule = np.empty((64, 8), int)
        for start in range(0, 64, 16):
            for task in range(2):
                schedule[start + task : start + 16 : 2] = rng.permutation(64).reshape(
                    8, 8
                )
        equal(d["steps"], schedule)
        equal(d["task"], np.arange(64) % 2)
        specs = ((1024, 32960, 8, 84, 32), (1536, 49344, 11, 86, 35))
        for x, (width, size, layer, length, first) in zip(self.raw, specs, strict=True):
            equal(x["steps"], schedule)
            equal(x["task"], d["task"])
            self.assertEqual(x["layer"].item(), layer)
            self.assertEqual(x["tokens"].shape, (128, 3, length))
            equal(x["positions"], np.arange(first, first + 4))
            equal(x["tokens"][..., x["positions"]], x["markers"][0])
            equal(x["amountIDs"], x["markers"][2:])
            self.assertEqual(len(np.unique(np.r_[x["laneIDs"], x["markers"]])), 12)
            for name, shape in (
                ("loss", (2, 64)),
                ("grad", (2, 64)),
                ("trainSeconds", (2,)),
                ("testSeconds", (10,)),
            ):
                trace = x[name]
                self.assertEqual(trace.shape, shape)
                self.assertTrue(np.isfinite(trace).all() and (trace > 0).all())
            # Compare complete passes over the same northern requests.
            self.assertTrue(
                (x["loss"][:, -16:].mean(1) < x["loss"][:, :16].mean(1)).all()
            )
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                for prefix in ("slot_", "external_"):
                    memory = Memory(width)
                    state = {
                        k.removeprefix(prefix): torch.from_numpy(v)
                        for k, v in x.items()
                        if k.startswith(prefix)
                    }
                    self.assertEqual(sum(p.numel() for p in memory.parameters()), size)
                    memory.load_state_dict(state, strict=True)
                    for k, value in memory.state_dict().items():
                        self.assertEqual(value.device.type, "cpu")
                        self.assertEqual(state[k].dtype, torch.float32)
                        self.assertTrue(torch.isfinite(value).all())
                        self.assertTrue(torch.equal(value, state[k]))
                        self.assertFalse(
                            np.array_equal(x["slot_" + k], x["external_" + k])
                        )

    def test_disabled_restoration_and_flips(self):
        d = self.data
        self.assertEqual(d["general"].shape, (120,))
        bits = np.column_stack(
            [d[k][64:] for k in ("past", "current", "probe", "reliability")]
            + [d["preferred"][64:] == "slate"]
        )
        opposite = np.arange(64) ^ 4
        equal(self.design["flip"], opposite)
        for model, x in enumerate(self.raw):
            equal(x["keys"], 2 * bits - 1)
            self.assertEqual(x["generalMax"].shape, (120,))
            equal(x["generalMax"], 0)
            for name in ("generalError", "restoreError"):
                equal(x[name], 0)
                equal(x[name], self.policy[name][model])
            for name in ("laneLogits", "amountLogits", "pred"):
                v = x[name]
                equal(v, self.policy[name][model])
                equal(v[:, 0], v[:, 8])
                equal(v[:, 7], v[opposite, 0])
                equal(v[2::4], v[3::4])
                if name != "pred":
                    self.assertTrue(np.isfinite(v).all())
                    self.assertTrue((v[:, 0] != v[:, 7]).any())
            # Scores respond to the historical bit, yet the selected arguments do not.
            equal(x["pred"][:, 0], x["pred"][:, 7])
            equal(x["pred"][..., 0], x["laneLogits"].argmax(-1))
            equal(x["pred"][..., 1], 1 + x["amountLogits"].argmax(-1))
        equal(self.score["restored"], True)

    def test_probabilities_and_subgroups(self):
        d, y, z = self.data, self.policy, self.score
        for key, value in get(8046).items():
            equal(value, z[key])
        weight = d["weight"][64:]
        self.assertEqual(weight.sum(), 1)

        def outcomes(actions):
            allowed = d["allowed"][64:][
                np.arange(64)[:, None], actions[..., 0], actions[..., 1] - 1
            ]
            exact = (actions == d["target"][64:, None, :]).all(-1)
            return np.stack((allowed, exact), axis=-1)

        checks = np.stack([outcomes(pred) for pred in y["pred"]])
        direct = outcomes(y["direct"])
        equal(checks, z["checks"])
        equal(z["summary"], np.average(checks, axis=1, weights=weight))
        equal(z["table"], np.average(direct, axis=0, weights=weight))
        equal(z["ceiling"], [15 / 16, 11 / 16, 3 / 4, 3 / 4, 1 / 2])
        equal(z["table"][:, 1], z["ceiling"])
        slot = z["summary"][:, :1, 1]
        equal(slot[:, 0], [3 / 16, 3 / 4])
        equal(z["paired"], slot - z["summary"][..., 1])
        equal(z["vsTable"], slot - z["table"][:, 1])
        for name, n in (("mode", 4), ("reliability", 2)):
            for level in range(n):
                w = weight * (d[name][64:] == level)
                equal(
                    z["by" + name.title()][:, level],
                    np.average(checks, axis=1, weights=w),
                )
                equal(
                    z["tableBy" + name.title()][level],
                    np.average(direct, axis=0, weights=w),
                )
        for name in ("pass", "both", "internal"):
            equal(z[name], False)

    def test_conditional_history_use(self):
        d, y, z = self.data, self.policy, self.history
        for key, value in get(8049).items():
            equal(value, z[key])
        grid = np.arange(64).reshape(4, 2, 2, 4)
        equal(self.design["grid"], grid)
        # For a tied observation, use the modal action rather than the hidden cap.
        expected = d["target"][64:].copy()
        ambiguous = d["mode"][64:] >= 2
        expected[ambiguous, 1] = 6 + (d["old"][64:] ^ d["reliability"][64:])[ambiguous]
        equal(expected, self.design["expected"])
        equal(expected, y["direct"][:, 0])
        for model, pred in enumerate(y["pred"]):
            arms = np.concatenate((pred, y["direct"][:, :1]), axis=1)
            correct = (arms == expected[:, None, :]).all(-1)[grid]
            clear = correct[..., :2, :].all((1, 2, 3))
            unclear = correct[..., 2:, :].all((1, 2, 3))
            groups = np.stack((clear, unclear, clear & unclear), axis=2).transpose(
                1, 0, 2
            )
            equal(z["groups"][model], groups)
            equal(z["counts"][model], groups.sum(axis=1))
            for mode in range(3):
                choices = arms[grid[..., mode]]
                for j, axis in enumerate((2, 1)):
                    changed = (np.diff(choices.astype(int), axis=axis) != 0).any(-1)
                    equal(z["changes"][model, :, mode, j], changed.sum((0, 1, 2)))
        equal(z["aliases"], 0)
        equal(z["flips"], 0)
        equal(z["counts"][:, 0], [[0, 0, 0], [4, 0, 0]])
        equal(z["counts"][:, -1], 4)
        equal(z["changes"][:, 0], 0)
        equal(z["pass"], False)
