import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_iodelta_run as r
import torch


class TestExtraction(unittest.TestCase):
    def test_segments(self):
        for heading in ("Request", "요청"):
            body = "a `소리` -> `123`!"
            sample = f"A. x\nB. y\n{heading}: {body}\nQuestion?\nAnswer:"
            with patch.object(
                r, "_offsets", return_value=[(i, i + 1) for i in range(len(sample))]
            ):
                masks = r.body_mask(None, [sample], torch.zeros((1, len(sample))))[0]
                chunks = [
                    "".join(c for c, m in zip(sample, row, strict=True) if m)
                    for row in masks
                ]
                self.assertEqual(chunks, ["소리", "123", body])

    def test_malformed(self):
        with self.assertRaises(ValueError):
            r.body_mask(None, ["A\nB\nRequest: `a`\nQ\nA"], [None])

    def test_visibility(self):
        with self.assertRaises(ValueError):
            r.collect(
                None, None, None, None, np.empty((64, 2)), np.ones((64, 4)), object(), 1
            )

    def test_route(self):
        history = np.array(list(np.ndindex(8, 2, 2, 2)))
        s = 1 - 2 * history[:, 2]
        counts = [np.count_nonzero(r.labels(s, history, k) != s) for k in range(8)]
        self.assertEqual(counts, [0, 0, 64, 0, 8, 0, 0, 64])
        np.testing.assert_array_equal(s, 1 - 2 * history[:, 2])

    def test_actual_sign(self):
        from types import SimpleNamespace

        from rtm_repair_iodelta_layer import DeltaMemory

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = SimpleNamespace(
                    language_model=SimpleNamespace(layers=[torch.nn.Identity(), None])
                )

            def forward(self, input_ids, **kw):
                return SimpleNamespace(logits=self.model.language_model.layers[0](x))

        torch.manual_seed(679)
        x = torch.randn((4, 6, 16))
        support = torch.randn((64, 3, 16))
        index = np.array(list(np.ndindex(8, 2, 2, 2)))
        m = DeltaMemory(support, torch.randn(64, 2, 16), index, 1 - 2 * index[:, 2])
        mask = torch.eye(6, dtype=torch.bool)[:3].repeat(4, 1, 1)
        a = r.measure(
            Tiny(),
            [0, 1],
            torch.zeros((4, 6), dtype=torch.long),
            mask,
            torch.tensor([[3, 1], [0, 0]]),
            m,
            1,
        )
        np.testing.assert_allclose(
            a["projection"],
            0.02 * a["score"][:, 0, None] * np.array([1, -1]),
            atol=1e-7,
        )
        np.testing.assert_allclose(
            a["parts"], x[:, :3].reshape(2, 2, 3, 16).mean(1).numpy()
        )
