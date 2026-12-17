"""Exercise the frozen-only code path with CPU test doubles, without external calls."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_rollout_runtime as train
import rtm_timing_seal as seal
import torch


class ProbeReadChecks(unittest.TestCase):
    def test_no_learning(self):
        model = seal.MODELS[0]
        prior = seal.raw(1114, model)
        record = seal.b.fresh.read(prior)
        digest = train.write.hidden.sha256_file
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            folder = Path(folder)
            public = folder / "public.json"
            public.write_text('{"public":[]}')
            bridge = torch.nn.Module()
            bridge.projection = torch.randn(
                48, 32, generator=torch.Generator().manual_seed(1116)
            )
            runtime = SimpleNamespace(
                model=torch.nn.Module(),
                device="cpu",
                layer_path="dummy",
                batch=lambda prompts: len(prompts),
                odds=lambda n, b, m: m[:, 24],
            )
            args = SimpleNamespace(
                data=folder / "input.json.gz",
                trained=prior,
                public=public,
                report=folder / "report",
                bridge=public,
                model=model,
                output=folder / "test.json.gz",
            )

            def stamp(path):
                return record["report"] if path == args.report else digest(path)

            x = torch.zeros(32, 64, 3, 2)
            x[..., 0, 1] = 0.75
            x[..., 1, 0] = 0.25
            data = {
                "run": 1637,
                "source": "synthetic",
                "bridges": {
                    model: {
                        "bridge": digest(public),
                        "public": digest(public),
                        "layer": "dummy",
                    }
                },
                "sets": [
                    {"version": v, "before": x.flip(-1).tolist(), "x": x.tolist()}
                    for v in range(12)
                ],
            }
            seal.b.fresh.write(args.data, data)

            def replace(obj, key, **kw):
                return stack.enter_context(patch.object(obj, key, **kw))

            replace(train, "HELD", new=seal.digest(data))
            replace(train.write.hidden, "sha256_file", side_effect=stamp)
            replace(train.write.hidden, "load_runtime", return_value=(runtime, bridge))
            replace(train.cross, "ordinary_logits", return_value=[])
            replace(train.cross, "ordinary_metrics", return_value={})
            learn = replace(
                seal.trial.canonical.update, "train", side_effect=AssertionError
            )
            for name in (
                "synchronize",
                "reset_peak_memory_stats",
                "max_memory_allocated",
            ):
                replace(torch.cuda, name, return_value=0)
            train.run(args)
            learn.assert_not_called()
            doc = seal.b.fresh.read(args.output)
            self.assertEqual(doc["matrix"], record["matrix"])
            self.assertEqual(doc["loss"], [])
            self.assertEqual(doc["trainSeconds"], 0.0)
            self.assertEqual(doc["trained"], digest(prior))
            self.assertEqual(doc["checkRows"], 3072)
            self.assertEqual(len(doc["predictions"]["learned"]), 24576)
            self.assertEqual(max(doc["checks"].values()), 0.0)
            self.assertNotEqual(
                doc["predictions"]["learned"], doc["predictions"]["frozen"]
            )

    def test_reject_outcomes_and_old_inputs(self):
        for row in (
            {"version": 0, "before": [], "x": []},
            {"version": 0, "before": [], "x": [], "y": []},
        ):
            with self.assertRaises(AssertionError):
                train.verify(
                    {"run": 1637, "sets": [row] * 12, "source": "bad", "bridges": {}}
                )
