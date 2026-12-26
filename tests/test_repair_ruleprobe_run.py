import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_ruleprobe_run as r
import torch
from test_repair_livevalue_run import _fixture
from test_repair_reliant_run import Net


def tok(text, add_special_tokens=True, return_offsets_mapping=False):
    if text.startswith("\n`"):
        return SimpleNamespace(
            input_ids=[3 + ord(c) % 6 for c in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )
    return SimpleNamespace(
        input_ids=([0] if add_special_tokens else []) + [5 if text == "?" else 3]
    )


class Mask(unittest.TestCase):
    def test_response(self):
        data = _fixture()[0]
        data["history"] = [f"`{k % 2}` -> `{k % 4}`:" for k in range(64)]
        data["query"] = [f"`{k % 3}` -> `{k % 5}`:" for k in range(128)]
        with redirect_stdout(StringIO()):
            x = r.capture(
                Net(),
                tok,
                [1, 2],
                data,
                "cpu",
                mass=np.ones((7, 128, 4, 2)),
                reindex=np.arange(64).reshape(16, 4)[:, :2],
            )
        self.assertEqual(x["logits"].shape, (31, 128, 2, 2))
        self.assertEqual(x["repeat"].max(), 0)
        for i in (1, 5):
            np.testing.assert_allclose(x["signal"][i], -x["signal"][i + 1])
        self.assertFalse(x["answerRepeat"].any())
        self.assertEqual(x["answer"].shape, (128, 2, 6))
        self.assertFalse(x["rule"].any())
        self.assertLessEqual(abs(x["delta"]).max(), 0.020001)
        for i, j in [(17, 29)]:
            expected = x["logits"][i + (data["route"][:, 0] == 2), np.arange(128)]
            np.testing.assert_array_equal(x["logits"][j], expected)
            np.testing.assert_array_equal(x["logits"][j + 1], x["logits"][i])
        np.testing.assert_allclose(x["dot"], 0.02 * x["signal"], atol=1e-6)

    def test_signs(self):
        f = r.src.io.load(r.src.DEST, r.src.PINS[7339])
        route = f["index"][:, :2]
        solver = r.Hypotheses(f["mass"], f["reindex"], route)
        for stage in range(9, 31):
            phase = [0, 2, 3, 6, 5, 3][(stage - 9) // 4]
            orientation = np.zeros(128, int)
            if stage < 29:
                orientation[:] = (stage - 9) % 4
            elif stage == 29:
                orientation[route[:, 0] == 2] = 1
            h = np.ones((16, 2), int)
            if stage < 29:
                h[:] = r.src.STATES[orientation[0]]
            elif stage == 29:
                h[4:6] = -1
            signs = f["receipt"] * np.tile(h, (1, 2)).flatten()
            got = solver(torch.tensor(signs), stage).numpy().reshape(128, 2)
            np.testing.assert_allclose(
                got[:, 0], f["score"][phase, orientation, np.arange(128)]
            )
            np.testing.assert_array_equal(got[:, 0], -got[:, 1])
        with self.assertRaises(ValueError):
            solver(torch.tensor(signs), 31)

    def test_source(self):
        from pathlib import Path

        with (
            patch.object(r.base, "run") as base,
            patch.object(
                r.src.io,
                "load",
                return_value={"general": None, "mass": None, "reindex": None},
            ),
            patch.object(r.src, "PINS", {7339: "test"}),
        ):
            r.collect("qwen", "net", Path("in"), "out")
        self.assertEqual(base.call_args.kwargs["base"], 7339)
