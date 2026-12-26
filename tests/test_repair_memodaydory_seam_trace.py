"""Small eager CPU allocations, views and lifetime checks."""

import unittest
import weakref

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("requires torch") from None

from rtm_repair_memodaydory_seam_trace import LiveStorage


class LiveStorageTest(unittest.TestCase):
    @torch.inference_mode()
    def test_preexisting_views_mutation_and_parameters(self):
        x = torch.arange(12, dtype=torch.float32)
        out = torch.empty_like(x)
        layer = torch.nn.Linear(12, 2)
        with LiveStorage() as watch:
            x.view(3, 4).transpose(0, 1).add_(1)
            torch.add(x, x, out=out)
            y = layer.weight[0].detach()
            self.assertEqual(watch.current(), 0)
            self.assertEqual(watch.peak, 0)
            z = x * y
            self.assertEqual(watch.current(), 12 * 4)
            del z
            self.assertEqual(watch.current(), 0)
        self.assertEqual(watch.peak, 48)

    @torch.inference_mode()
    def test_small_view_keeps_full_storage_and_its_weakref_only(self):
        with LiveStorage() as watch:
            x = torch.zeros(16, dtype=torch.float64)
            original = weakref.ref(x)
            y = x[3:5]
            alias = y.detach().view(torch.uint8)
            alias.zero_()
            self.assertEqual(watch.current(), 128)
            del x, y
            self.assertIsNone(original())
            self.assertEqual(watch.current(), 128)
            storage = alias.untyped_storage()
            del alias
            self.assertEqual(watch.current(), 128)
            del storage
            self.assertEqual(watch.current(), 0)
        self.assertEqual(watch.peak, 128)

    @torch.inference_mode()
    def test_spans_and_simultaneous_outputs(self):
        with LiveStorage() as watch:
            x = torch.ones(100, dtype=torch.float32)
            x = x.sin()
            self.assertEqual(watch.current(), 400)
            self.assertEqual(watch.peak, 800)
            watch.mark()
            self.assertEqual(watch.span, 400)
            y = x[:5].clone()
            self.assertEqual(watch.span, 420)
            del x
            watch.mark()
            self.assertEqual(watch.span, 20)
            self.assertEqual(watch.peak, 800)
        self.assertEqual(watch.current(), 20)
        del y
        self.assertEqual(watch.current(), 0)
        self.assertEqual(watch.span, 20)

    @torch.inference_mode()
    def test_lists_and_multiple_results(self):
        x = torch.ones((3, 4), dtype=torch.float32)
        with LiveStorage() as watch:
            parts = x.split(1)
            self.assertEqual(watch.current(), 0)
            a, b = torch.max(x, dim=1)
            self.assertEqual(watch.current(), 3 * (4 + 8))
            results = torch._foreach_add(parts, 2.0)
            self.assertEqual(watch.current(), 3 * (4 + 8) + 3 * 4 * 4)
            del a, b, results
            self.assertEqual(watch.current(), 0)
            self.assertEqual(watch.peak, 84)

    @torch.inference_mode()
    def test_reuse_and_resize(self):
        with LiveStorage() as watch:
            for _ in range(60):
                a = torch.tensor([1, 2, 3], dtype=torch.int64)
                self.assertEqual(watch.current(), 24)
                del a
            self.assertEqual(watch.current(), 0)
            self.assertEqual(watch.peak, 24)
            x = torch.empty(0, dtype=torch.float32)
            x.resize_(20)
            self.assertEqual(watch.current(), 80)
            x.resize_(1)
            self.assertEqual(watch.current(), 80)
            del x
            self.assertEqual(watch.current(), 0)
            self.assertEqual(watch.peak, 80)

    def test_exception_cleanup_and_fresh_entry(self):
        watch = LiveStorage()
        with self.assertRaises(RuntimeError), watch:
            x = torch.ones(2, dtype=torch.float32)
            x.reshape(3)
        del x
        untracked = torch.zeros(31)
        self.assertEqual(watch.peak, 8)
        self.assertEqual(watch.current(), 0)
        with watch:
            self.assertEqual(watch.peak, 0)
            with self.assertRaises(RuntimeError), watch:
                self.fail("Reentered the tracer")
            tmp = untracked[:3].clone()
            self.assertEqual(watch.current(), 12)
            del tmp
        self.assertEqual(watch.peak, 12)
        self.assertEqual(watch.current(), 0)


if __name__ == "__main__":
    unittest.main()
