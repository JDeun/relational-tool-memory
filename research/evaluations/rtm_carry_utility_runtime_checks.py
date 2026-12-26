"""R1600. CPU-only exercise of training, withdrawal, replay and proof rejection."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_blocks as blocks
import rtm_carry_utility_train as train
import rtm_timing_forecast as check
import torch


class Internal(unittest.TestCase):
    def test_writes(self):
        model = "olmo-1b"
        test = check
        real = test.b.fresh.read(check.source.PATH)
        ref = test.b.fresh.read(test.root / f"rtm-autoresearch-903-{model}.json.gz")[
            "report"
        ]
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            home = Path(folder)
            public = home / "public.json"
            public.write_text('{"public":[]}')
            bridge = torch.nn.Module()
            bridge.projection = torch.randn(
                48, 32, generator=torch.Generator().manual_seed(1600)
            )
            runtime = SimpleNamespace(
                model=torch.nn.Module(),
                device="cpu",
                layer_path=real["bridges"][model]["layer"],
                batch=lambda prompts: len(prompts),
                odds=lambda n, b, m: 2 * m[:, 24] - m[:, 27],
            )
            args = SimpleNamespace(
                model=model,
                bridge=home / "bridge",
                data=check.source.PATH,
                public=public,
                utility_blocks=blocks.PATH,
                report=home / "report",
                output=home / "proof.json.gz",
            )
            hashes = {
                blocks.PATH: train.write.hidden.sha256_file(blocks.PATH),
                args.report: ref,
                args.bridge: real["bridges"][model]["bridge"],
                args.public: real["bridges"][model]["public"],
            }

            def replace(obj, k, **kw):
                stack.enter_context(patch.object(obj, k, **kw))

            replace(train.write.hidden, "sha256_file", side_effect=hashes.__getitem__)
            replace(train.write.hidden, "load_runtime", return_value=(runtime, bridge))
            replace(train.cross, "ordinary_logits", return_value=[])
            replace(
                train.cross,
                "ordinary_metrics",
                return_value={"fake": {"cases": 612, "maxLogitDelta": 0}},
            )
            for k in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
                replace(torch.cuda, k, return_value=0)
            train.run(args)
            proof = test.b.fresh.read(args.output)

            scores, valid, preserved = check.engine.validate(
                proof, model, ref, run=1600
            )
            self.assertTrue(valid and preserved)
            self.assertTrue(scores.any())
            self.assertEqual(proof["objective"], "weighted")
            self.assertEqual(len(proof["loss"]), 64)
            for k, v in (
                ("objective", "tool"),
                ("blocks", "wrong"),
                ("orientation", []),
                ("inputs", train.base.ALIGNED),
            ):
                with self.assertRaises(AssertionError):
                    check.engine.validate(proof | {k: v}, model, ref, run=1600)
            with self.assertRaises(AssertionError):
                check.engine.validate(proof, model, ref, run=1114)
