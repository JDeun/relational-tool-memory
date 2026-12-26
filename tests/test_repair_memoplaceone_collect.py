"""Synthetic final-token logging checks without a model or accelerator."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import numpy as np
    from rtm_repair_memoplaceone_collect import QueryLog


@unittest.skipIf(torch is None, "Requires PyTorch")
class QueryLogTest(unittest.TestCase):
    def setUp(self):
        self.train = torch.arange(1024 * 3, dtype=torch.float32).reshape(1024, 3)
        self.test = (self.train * 0.125).to(torch.bfloat16)
        self.general = self.train[:120].double()

    def collect(
        self, indices=None, training=64, missing=None, changed=None, general=120
    ):
        recorder = QueryLog()
        if indices is None:
            indices = torch.randperm(1024, generator=torch.Generator().manual_seed(47))
        for ix in indices.split(16)[:training]:
            # Malformed indices must reach the logger, not fail in this fixture.
            inputs = self.train[ix % 1024].clone().requires_grad_()
            source = ix.clone()
            log = recorder.training(source)
            source.fill_(-1)
            self.assertIsNone(log(inputs))
            with torch.no_grad():
                inputs.zero_()
        for i, name in enumerate(("slot0", "external0", "slot1", "external1")):
            log = recorder.eval_path(name)
            values = self.test.clone()
            if name == missing:
                values = values[:-1]
            if name == changed:
                values = values.roll(1, dims=0)
            for part in values.split(29 + i):
                h = torch.stack((torch.zeros_like(part), part), dim=1)
                self.assertIsNone(log(h))
                h.zero_()
        # Multiple calls per callback and callbacks per path are both valid.
        for i, part in enumerate(self.general[:general].split(31)):
            h = torch.zeros(len(part), i + 1, 3, dtype=part.dtype)
            h[:, -1] = part
            recorder.general()(h)
            h.fill_(-1)
        return recorder

    def test_detached_pre_edit_snapshots_and_order(self):
        data = self.collect().finish()
        self.assertEqual(set(data), {"trainQuery", "testQuery", "generalQuery"})
        for key, values in (
            ("trainQuery", self.train),
            ("testQuery", self.test),
            ("generalQuery", self.general),
        ):
            self.assertEqual(data[key].dtype, np.float32)
            np.testing.assert_array_equal(data[key], values.float().numpy())

    def test_missing_duplicate_and_out_of_range_training_rows(self):
        with self.assertRaisesRegex(ValueError, "64"):
            self.collect(training=63).finish()
        for index in (1, -1, 1024):
            indices = torch.arange(1024)
            indices[0] = index
            with self.assertRaisesRegex(ValueError, "exactly once"):
                self.collect(indices).finish()
        recorder = QueryLog()
        callback = recorder.training(torch.arange(2))
        with self.assertRaisesRegex(ValueError, "length"):
            callback(self.train[:1])
        callback(self.train[:2])
        with self.assertRaisesRegex(ValueError, "extra"):
            callback(self.train[:2])

    def test_paths_require_same_length_values_and_order(self):
        for name in ("slot0", "external0", "slot1", "external1"):
            with self.assertRaisesRegex(ValueError, name):
                self.collect(missing=name).finish()
            with self.assertRaisesRegex(ValueError, "differ"):
                self.collect(changed=name).finish()
        with self.assertRaisesRegex(ValueError, "general"):
            self.collect(general=119).finish()
        recorder = self.collect()
        recorder.general()(self.general[:1])
        with self.assertRaisesRegex(ValueError, "general"):
            recorder.finish()

    def test_finite_float_exports_and_guarded_callbacks(self):
        self.general[10, 1] = float("inf")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.collect().finish()
        self.general[10, 1] = 1e100
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.collect().finish()
        recorder = QueryLog()
        with self.assertRaisesRegex(ValueError, "Unknown"):
            recorder.eval_path("off")
        for ix in (
            torch.arange(3).int(),
            torch.empty(0, dtype=torch.long),
            torch.arange(4).view(2, 2),
        ):
            with self.assertRaisesRegex(ValueError, "long"):
                recorder.training(ix)
        log = recorder.general()
        for bad in (torch.zeros(2, 0, 3), torch.zeros(2, 3, 1, 1), self.train.long()):
            with self.assertRaisesRegex(ValueError, "floating"):
                log(bad)
        log(self.train)
        with self.assertRaisesRegex(ValueError, "width"):
            log(self.train[:, :2])
