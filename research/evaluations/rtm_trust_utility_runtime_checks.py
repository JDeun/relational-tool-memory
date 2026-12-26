"""R1226. CPU-only exercise of training, withdrawal, replay and proof rejection."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rtm_trust_utility_paths as check
import rtm_trust_utility_train as train
import torch


class Internal(unittest.TestCase):
    def test_writes(self):
        model = "olmo-1b"
        test = check
        real = test.b.fresh.read(check.data.PATH)
        ref = test.b.fresh.read(test.root / f"rtm-autoresearch-903-{model}.json.gz")[
            "report"
        ]
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            home = Path(folder)
            public = home / "public.json"
            public.write_text('{"public":[]}')
            bridge = torch.nn.Module()
            bridge.projection = torch.randn(
                48, 32, generator=torch.Generator().manual_seed(1226)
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
                data=check.data.PATH,
                public=public,
                report=home / "report",
                output=home / "proof.json.gz",
            )
            hashes = {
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
            raw = home / f"rtm-autoresearch-1226-{model}.json.gz"

            def read(p):
                if p == raw:
                    return proof
                assert p == home / f"rtm-autoresearch-903-{model}.json.gz"
                return {"report": ref}

            replace(check, "root", new=home)
            replace(check.b.fresh, "read", side_effect=read)
            flags, meta = check.proof(real, model)
            checks = meta[model]["checks"]
            self.assertEqual(max(checks.values()), 0.0)
            self.assertEqual(len(flags[model]), 128)
            self.assertTrue(any(proof["predictions"]["residual"]))
            proof["predictions"]["removed"][0] = 0.01
            with self.assertRaises(AssertionError):
                check.proof(real, model)
