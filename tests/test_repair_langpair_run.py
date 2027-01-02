"""One frozen reader, distinct token lengths, and a single pair of bypass checks."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_langpair_run as app
import torch
from test_repair_anchorkey_layer import Tiny

base = app.base


class Tokenizer:
    def __call__(self, text, return_tensors=None):
        ids = [0, 2, 3, 4] + [5] * int(text)
        return SimpleNamespace(
            input_ids=torch.tensor([ids]) if return_tensors == "pt" else ids
        )


class LanguageRun(unittest.TestCase):
    def setUp(self):
        self.data = {
            "prompt": np.stack([np.full((64, 2), k) for k in "123"]),
            "route": np.stack([np.full((64, 2), k) for k in "012"]),
            "receipt": np.tile(np.array([-1, 1]), (64, 2, 1)),
        }

    def simulate(self):
        net = Tiny().eval()
        coef = np.eye(10)[:2]
        old = {
            "coef": coef,
            "unit": base.before.StatusAdapter(coef, base.parent.SCALE[0]).unit.numpy(),
        }
        src = SimpleNamespace(
            io=SimpleNamespace(load=Mock(side_effect=[self.data, old]), save=Mock()),
            PINS={7018: "dataset", 6899: "weights"},
            MODELS=("qwen", "gemma"),
            DEST=Path("data.json"),
            REG="registry",
            file=lambda n, name: Path(f"{n}-{name}.json"),
        )
        root = Path("/synthetic-langpair")
        metadata = '{"revision":"test","ids":[2,1],"block":0}'
        ordinary = torch.tensor([[0.0, 1.0]] * 6)

        def positions(tok, prompts, tokens):
            return torch.tensor([1, 2, 3]).repeat(len(prompts), 1)

        with (
            patch.dict(
                sys.modules, rtm_trust_local_qwen=SimpleNamespace(ORDINARY=["0"] * 6)
            ),
            patch.object(Path, "read_text", return_value=metadata),
            patch.object(torch, "set_num_threads"),
            patch.object(torch, "set_float32_matmul_precision"),
            patch.object(
                base.before.checkpoint,
                "reader",
                return_value=(net, Tokenizer(), "test", 0),
            ) as reader,
            patch.object(
                base.before.checkpoint, "alternatives", return_value=([2, 1], " ")
            ),
            patch.object(base.before.prev.base, "block", return_value=0),
            patch.object(base.before, "ordinary", return_value=ordinary) as bypass,
            patch.object(base.runner.source, "positions", side_effect=positions),
            patch("builtins.print"),
        ):
            app.run("qwen", root, root, root, "cpu", source=src)
        reader.assert_called_once()
        self.assertEqual(bypass.call_count, 2)
        self.assertTrue(all(not m._forward_pre_hooks for m in net.modules()))
        src.io.save.assert_called_once()
        dest, meta, out = src.io.save.call_args.args
        self.assertEqual(dest, root / "7019-qwen.json")
        return meta, out

    def test_shared_capture_per_condition(self):
        meta, out = self.simulate()
        self.assertEqual(meta["sources"], ["dataset", "weights"])
        self.assertEqual(meta["physicalMode"], "shared")
        self.assertEqual(
            meta["forwardRows"],
            {
                "shared": 3072,
                "blank": 384,
                "physical": 1152,
                "route": 384,
                "ordinary": 12,
            },
        )
        total = 128 * (5 + 6 + 7)
        self.assertEqual(
            meta["forwardTokens"],
            {
                "shared": 8 * total,
                "blank": total,
                "physical": 3 * total,
                "route": 128 * (4 + 5 + 6),
                "ordinary": 48,
            },
        )
        for key, x in out.items():
            if key.startswith("ordinary"):
                self.assertEqual(x.shape, (6,))
            else:
                self.assertEqual(len(x), 3)
        self.assertFalse(
            any(k in out for k in ("splitLogits", "statusLogits", "signalLogits"))
        )
        self.assertEqual(out["sharedLogits"].shape, (3, 1024, 2))
        self.assertEqual(out["blankLogits"].shape, (3, 128, 2))
        self.assertEqual(out["routeLogits"].shape, (3, 128, 2))
        np.testing.assert_array_equal(out["promptTokens"][:, 0], [5, 6, 7])
        np.testing.assert_array_equal(out["routeTokens"][:, 0], [4, 5, 6])
        first = np.arange(64) * 16 + np.arange(64) % 8
        ix = np.column_stack([first, first ^ 14]).ravel()
        for step in range(3):
            idx = ix ^ int(step == 1)
            for key in ("Logits", "Plane", "StatusChange", "Change"):
                np.testing.assert_array_equal(
                    out["physical" + key][:, step], out["shared" + key][:, idx]
                )
            for state in out["physicalState"][:, step]:
                np.testing.assert_array_equal(state, base.rows(64)[idx])

    def test_missing_condition(self):
        self.data["route"] = self.data["route"][:-1]
        with self.assertRaisesRegex(ValueError, "prompt panels"):
            self.simulate()
