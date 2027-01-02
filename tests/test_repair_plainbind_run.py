"""Synthetic character offsets and scoped replacement for plain binding."""

import sys
import unittest
from unittest.mock import Mock, patch

import rtm_repair_plainbind_run as app
import torch

TEXT = "A. one\nB. two\n요청: 바꿔요.\n작업은?\n답:"


def encoded(text):
    spans = [(0, 0)]
    for j, c in enumerate(text):
        if c == "\n" and text[j - 1] == ".":
            spans[-1] = (j - 1, j + 1)
        else:
            spans.append((j, j + 1))
    ids = torch.arange(len(spans))[None]
    return {"input_ids": ids, "offset_mapping": [spans]}


class PlainBinding(unittest.TestCase):
    def test_unmarked_sites(self):
        for text in (TEXT, TEXT.replace("요청: 바꿔요.", "Request: Change.")):
            batch = encoded(text)
            sites = app.positions(Mock(return_value=batch), [text], batch["input_ids"])
            self.assertEqual(sites.tolist(), [[6, 13, text.index(".\n") + 1]])
            self.assertEqual(sites.dtype, torch.long)

    def test_invalid_sites(self):
        for index, span in ((5, (5, 6)), (6, (5, 8)), (6, (0, 0))):
            batch = encoded(TEXT)
            batch["offset_mapping"][0][index] = span
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                app.positions(Mock(return_value=batch), [TEXT], batch["input_ids"])
        batch = encoded(TEXT)
        spans = batch["offset_mapping"][0]
        spans[6], spans[13] = spans[13], spans[6]
        with self.assertRaisesRegex(ValueError, "ordered"):
            app.positions(Mock(return_value=batch), [TEXT], batch["input_ids"])

    def test_reject_markers_and_missing_lines(self):
        for text in (TEXT.replace("one", "one. State: pending"), TEXT[:-3]):
            with self.assertRaisesRegex(ValueError, "plain"):
                app.positions(None, [text], encoded(text)["input_ids"])

    def test_scoped_capture(self):
        original = app.base.runner.source.positions
        source = object()
        for fail in (False, True):

            def read(*args, fail=fail, **kwargs):
                self.assertIs(app.base.runner.source.positions, app.positions)
                if fail:
                    raise RuntimeError("interrupted")

            with (
                patch.dict(sys.modules, rtm_repair_plainbind_data=source),
                patch.object(app.base, "run", side_effect=read) as capture,
            ):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        app.run("qwen", None, None, None, "cpu")
                else:
                    app.run("qwen", None, None, None, "cpu")
            self.assertIs(app.base.runner.source.positions, original)
            capture.assert_called_once_with(
                "qwen",
                None,
                None,
                None,
                "cpu",
                source=source,
                start=7030,
                physical="shared",
                modes=("shared", "blank"),
                panels=1,
            )
