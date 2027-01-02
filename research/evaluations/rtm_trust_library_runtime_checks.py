"""R1296. CPU-only exercise of training, withdrawal, replay and proof rejection."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rtm_trust_library_assess as check
import rtm_trust_library_train as train
import torch


class Internal(unittest.TestCase):
    def test_writes(self):
        model = "olmo-1b"
        test = check
        real = test.b.fresh.read(check.direct.data.PATH)
        ref = test.b.fresh.read(test.root / f"rtm-autoresearch-903-{model}.json.gz")[
            "report"
        ]
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            home = Path(folder)
            public = home / "public.json"
            public.write_text('{"public":[]}')
            bridge = torch.nn.Module()
            bridge.projection = torch.randn(
                48, 32, generator=torch.Generator().manual_seed(1296)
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
                data=check.direct.data.PATH,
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

            out, meta = check.verify(model, proof)
            self.assertTrue(meta["valid"])
            self.assertTrue(out["residual"].any())
            self.assertEqual(max(meta["checks"].values()), 0)
            proof["predictions"]["removed"][0] = 0.01
            self.assertFalse(check.verify(model, proof)[1]["valid"])
            proof["run"] = 1056
            with self.assertRaises(AssertionError):
                check.verify(model, proof)

    def test_odds(self):
        for p in (0, 0.125, 0.6, 1):
            x = torch.zeros(1, 16, dtype=torch.float64)
            x[0, :2] = torch.tensor([1 - p, p], dtype=x.dtype) / 2
            x[0, 9] = 0.5
            z = train.fit.masses(x)
            for shift in (-1.0, 0.0, 0.125, 1.0):
                s = torch.tensor([shift], dtype=x.dtype)
                pred = train.fit.combine(z, s)
                ref = p * torch.exp(16 * s) / (1 - p + p * torch.exp(16 * s))
                torch.testing.assert_close(pred, ref)
            _, _, rev = train.fit.inputs(x.numpy(), "cpu", True)
            torch.testing.assert_close(rev, z.float())

    def test_excluded_family(self):
        data = check.direct.data
        doc = check.b.fresh.read(data.lib.PATH)
        t = data.tables(doc, 1)
        doc["likelihood"][10] = [0.5] * 99
        doc["a"][15] = [1 / 99] * 99
        for k, v in data.tables(doc, 1).items():
            self.assertTrue((v == t[k]).all())
