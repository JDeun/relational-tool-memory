"""Ensure role contrasts cannot become the answer state by accident."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayanchor_run as capture
from rtm_repair_memodayanchor_policy import view
from rtm_repair_memodayanchor_verify import difference


def example():
    text = np.repeat(np.arange(192).astype(str), 2)
    flip = text[np.arange(384) ^ 2]
    return {
        "trainPrompts": np.char.add("raw", text[:128]),
        "prompts": np.char.add("raw", text[128:]),
        "trainMarked": text[:128],
        "marked": text[128:],
        "trainOpposite": flip[:128],
        "opposite": flip[128:],
        "general": np.arange(120),
    }


class RoleTests(unittest.TestCase):
    def test_current_only(self):
        d = example()
        seen = []

        def fake(tail, tok, panel, episodes, device, *, sample, opposite):
            self.assertEqual(set(panel), {"trainPrompts", "prompts", "general"})
            self.assertEqual(len(set((sample % 32).tolist())), 32)
            self.assertEqual(len(set((sample // 32).tolist())), 120)
            seen.append((panel, opposite))
            return {"sample": sample.numpy(), "arg": np.array(len(seen))}

        with patch.object(capture, "fit_view", fake):
            raw = capture.capture(None, None, d, None, "cpu")
        self.assertEqual(len(seen), 3)
        self.assertIsNone(seen[0][1])
        self.assertIsNone(seen[1][1])
        np.testing.assert_array_equal(seen[0][0]["prompts"], d["prompts"])
        np.testing.assert_array_equal(seen[2][0]["prompts"], seen[1][0]["prompts"])
        np.testing.assert_array_equal(seen[2][1][128:], d["opposite"])
        self.assertEqual(view(raw, 1)["arg"], 2)
        with self.assertRaises(ValueError):
            view(raw, 3)
        with self.assertRaises(ValueError):
            capture.inputs(d, "revealed")

    def test_nonzero_contrast(self):
        d = example()
        x = np.repeat(np.arange(192), 2).astype(float)[:, None]
        h = np.stack([np.zeros_like(x), x, x - x[np.arange(384) ^ 2]])
        raw = {"h": h, "final": h * 2, "logits": np.zeros((3, 3, 7, 3))}
        np.testing.assert_array_equal(difference(raw, d), [0, 0])
        raw["h"][2, 139] = 0
        with self.assertRaises(ValueError):
            difference(raw, d)
