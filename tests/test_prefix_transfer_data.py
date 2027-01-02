"""Check the R5868 past-only collection without reading predictions or saving files."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_identifier_data as prior
import rtm_prefix_transfer_data as m


class PrefixTransferDataTest(unittest.TestCase):
    def test_only_historical_inputs_and_original_pack(self):
        original = prior.io.load(prior.old.DEST, prior.ORIGINAL)
        with (
            patch.object(m.io, "save", side_effect=AssertionError),
            patch.object(m.io, "load", wraps=m.io.load) as load,
            patch.object(m.native, "run", wraps=m.native.run) as run,
        ):
            meta, observation, text_meta, text = m.report()
        self.assertEqual(
            load.call_args_list,
            [
                call(prior.old.DEST, prior.ORIGINAL),
                call(prior.prior.DEST, prior.BEFORE),
                call(prior.DEST, m.IDENTIFIER),
            ],
        )
        self.assertEqual(
            run.call_args_list,
            [
                call(name, marker, reverse=False, strict=strict)
                for name in m.native.NAMES
                for marker in ("birch", "buttercup")
                for strict in (True, False)
            ],
        )
        self.assertEqual(m.DEST.name, "rtm-autoresearch-5868-prefix-observations.json")
        self.assertEqual(m.TEXT.name, "rtm-autoresearch-5868-prefix-text.json")
        self.assertEqual(meta["held"], m.native.NAMES)
        self.assertEqual(meta["prior"], [prior.ORIGINAL, prior.BEFORE, m.IDENTIFIER])
        self.assertEqual(text_meta, {"registration": m.REG, "run": 5868})
        self.assertEqual(set(observation), {"rows", "messages", "notes"})
        rows = observation["rows"]
        self.assertEqual(rows.shape, (12, 2, 2, 7))
        self.assertEqual(observation["messages"].shape, (28, 2))
        self.assertEqual(observation["notes"].shape, (28, 2, 2))
        for key in ("messages", "notes"):
            np.testing.assert_array_equal(observation[key][:16], original[key][:16])
        for i in range(2):
            np.testing.assert_array_equal(
                rows[:, i, :, -1], observation["messages"][16:]
            )
        np.testing.assert_array_equal(
            observation["notes"][16:], [m.native.NOTES[n] for n in m.native.NAMES]
        )
        expected = prior.pack(observation["messages"], observation["notes"])
        self.assertIs(m.pack, prior.pack)
        self.assertEqual(
            set(text), {"records", "devNotes", "ids", "prompts", "table", "direct"}
        )
        for key in text:
            np.testing.assert_array_equal(text[key], expected[key])

    def test_duplicate_tools_and_descriptions(self):
        with (
            patch.object(m.native, "NAMES", prior.native.NAMES),
            self.assertRaisesRegex(ValueError, "Duplicate"),
        ):
            m.report()
        for source in (prior.old.native, prior.prior.novel, prior.native):
            duplicate = tuple(
                tuple(t.rstrip(".") for t in wording)
                for wording in source.NOTES[source.NAMES[0]]
            )
            with (
                patch.dict(m.native.NOTES, {m.native.NAMES[0]: duplicate}),
                self.assertRaisesRegex(ValueError, "Repeated"),
            ):
                m.report()

    def test_reject_old_diagnostic(self):
        run = m.native.run
        old = m.io.load(prior.DEST, m.IDENTIFIER)["messages"][-1, 0]

        def duplicate(name, marker, reverse, strict):
            if name == "cmath" and strict:
                return (1, "Error", old, old)
            return run(name, marker, reverse, strict)

        with (
            patch.object(m.native, "run", side_effect=duplicate),
            self.assertRaisesRegex(ValueError, "Repeated"),
        ):
            m.report()

    def test_reject_marker_sensitive_or_invalid_events(self):
        for response in (
            (1, "Error", "birch", "birch"),
            (2, "Error", "word", "word"),
            (1, "Error", "word", "other"),
        ):
            with (
                patch.object(m.native, "run", return_value=response),
                self.assertRaisesRegex(ValueError, "Invalid historical"),
            ):
                m.report()
        run = m.native.run

        def changed(name, marker, reverse, strict):
            if name == "cmath" and marker == "buttercup":
                return (2 - int(strict), "Error", "unrelated", "unrelated")
            return run(name, marker, reverse, strict)

        with (
            patch.object(m.native, "run", side_effect=changed),
            self.assertRaisesRegex(ValueError, "Marker-dependent"),
        ):
            m.report()
