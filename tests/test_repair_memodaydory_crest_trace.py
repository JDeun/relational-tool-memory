"""Synthetic tests for dispatcher peak attribution."""

import json
import unittest
import weakref

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("requires torch") from None

from rtm_repair_memodaydory_crest_trace import Located
from rtm_repair_memodaydory_seam_trace import LiveStorage


class LocatedTest(unittest.TestCase):
    @torch.inference_mode()
    def test_first_max_and_inherited_stage(self):
        with Located() as watch:
            x = torch.ones((2, 3), dtype=torch.float32)
            watch.set_stage(4)
            watch.mark()
            x = x.sin()
            x = x.cos()
            self.assertEqual(watch.span, 48)
            watch.set_stage(1)
            view = x[1]
            del x
            watch.set_stage(52)
            del view
            self.assertEqual(watch.current(), 0)
            records = watch.rows()
        self.assertEqual(records, watch.rows())
        self.assertEqual([r["stage"] for r in records], [-1, 1, 4, 52])
        self.assertEqual(records[0]["op"], "aten.ones.default")
        self.assertEqual(
            records[2],
            {
                "stage": 4,
                "peak": 48,
                "op": "aten.sin.default",
                "shape": [2, 3],
                "bytes": 24,
            },
        )
        for i in (1, 3):
            self.assertEqual(records[i]["peak"], 24)
            self.assertEqual(records[i]["op"], "inherited")
            self.assertIsNone(records[i]["shape"])
            self.assertEqual(records[i]["bytes"], 0)
        records[2]["shape"][0] = 42
        self.assertEqual(watch.rows()[2]["shape"], [2, 3])
        json.dumps(watch.rows())

    @torch.inference_mode()
    def test_multiple_outputs_retention_and_revisit(self):
        input_tensor = torch.ones((3, 4), dtype=torch.float32)
        with Located() as watch:
            watch.set_stage(0)
            values, indices = torch.max(input_tensor, dim=1)
            self.assertEqual(
                watch.rows(),
                [
                    {
                        "stage": 0,
                        "peak": 36,
                        "op": "aten.max.dim",
                        "shape": [3],
                        "bytes": 24,
                    }
                ],
            )
            ref = weakref.ref(indices)
            del values, indices
            self.assertIsNone(ref())
            self.assertEqual(watch.current(), 0)
            watch.set_stage(1)
            x = torch.empty(10, dtype=torch.float32)
            watch.set_stage(0)
            self.assertEqual(watch.rows()[0]["op"], "inherited")
            self.assertEqual(watch.rows()[0]["peak"], 40)
            del x
            torch.empty(10, dtype=torch.float32)
            self.assertEqual(watch.rows()[0]["op"], "inherited")
            torch.zeros(11, dtype=torch.float32)
            self.assertEqual(watch.rows()[0]["op"], "aten.zeros.default")
            self.assertEqual(watch.current(), 0)
        self.assertEqual(watch.peak, 44)

    @torch.inference_mode()
    def test_global_matches_uninstrumented_stages(self):
        before = torch.randn((4, 6), dtype=torch.float64)

        def run(watch):
            samples = []
            with watch:
                x = before[:, 1:]
                for j in range(5):
                    if isinstance(watch, Located):
                        watch.set_stage(j)
                    x = x.cos()
                    parts = torch._foreach_add([x[:1], x[1:]], 1.0)
                    watch.mark()
                    x = torch.cat(parts)
                    del parts
                    samples.append((watch.current(), watch.peak, watch.span))
                del x
            return samples, watch.current(), watch.peak

        located = Located()
        self.assertEqual(run(located), run(LiveStorage()))
        self.assertEqual(max(row["peak"] for row in located.rows()), located.peak)
        self.assertEqual(located.current(), 0)

    def test_stages_reentry_and_abort(self):
        watch = Located()
        with self.assertRaises(RuntimeError):
            watch.set_stage(0)
        with self.assertRaisesRegex(RuntimeError, "stop"), watch:
            watch.set_stage(51)
            torch.empty(3, dtype=torch.float32)
            with self.assertRaises(RuntimeError), watch:
                self.fail("unexpected nested entry")
            self.assertEqual(watch.peak, 12)
            raise RuntimeError("stop")
        self.assertEqual(watch.rows()[0]["stage"], 51)
        with watch:
            self.assertEqual(watch.rows(), [])
            for stage in (-2, 53, True, "0", 1.0, None):
                with self.assertRaises(ValueError):
                    watch.set_stage(stage)
            watch.set_stage(-1)
            self.assertEqual(watch.rows()[0]["peak"], 0)
            self.assertEqual(watch.peak, 0)
            watch.set_stage(0)
            x = torch.empty(0, dtype=torch.float32)
            x.resize_(7)
            self.assertEqual(watch.rows()[-1]["bytes"], 28)
            del x
        self.assertEqual(watch.current(), 0)


if __name__ == "__main__":
    unittest.main()
