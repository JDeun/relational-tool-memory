"""Check archived vocabulary and both historical markers, without target calls."""

import atexit
import re
import sys
import unittest
from contextlib import ExitStack
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_concordance_data as previous
import rtm_reliance_first as m

OBS = "4d8a5cad447b55199baab69d6227e44ec006d6d4e76eb35d540cdfc105ca0d7f"


class RelianceFirst(unittest.TestCase):
    def test_unused_modules_messages_and_descriptions(self):
        p = previous.prior
        old = (
            p.old.NAMES
            + p.prior.prior.novel.NAMES
            + p.prior.native.NAMES
            + p.native.NAMES
            + previous.base.data.native.NAMES
            + previous.native.NAMES
        )
        self.assertEqual(m.NAMES, tuple(m.NOTES))
        self.assertEqual(len(m.NAMES), 12)
        self.assertTrue(set(m.NAMES) <= sys.stdlib_module_names)
        self.assertEqual(len({n.casefold() for n in old + m.NAMES}), 100)
        history = (
            *p._history(),
            previous.io.load(p.DEST, previous.base.data.BEFORE),
            previous.io.load(previous.base.data.DEST, previous.base.OBS),
            previous.io.load(previous.DEST, OBS),
        )
        messages = np.array(
            [
                [m.run(name, "hazel", False, strict)[-1] for strict in (True, False)]
                for name in m.NAMES
            ]
        )
        notes = np.array([m.NOTES[name] for name in m.NAMES])
        self.assertEqual(notes.shape, (12, 2, 2))
        for key, new, n in (("messages", messages, 176), ("notes", notes, 352)):
            old_text = {
                s.strip().rstrip(".").casefold()
                for i, v in enumerate(history)
                for s in v[key][16 if i else 0 :].flat
            }
            self.assertEqual(len(old_text), n)
            self.assertEqual(
                len(old_text | {s.strip().rstrip(".").casefold() for s in new.flat}),
                n + new.size,
            )
        modules = re.compile(r"\b(?:" + "|".join(m.NAMES) + r")\b", re.IGNORECASE)
        for s in notes.flat:
            self.assertRegex(s, r"^[A-Z][a-z ]+$")
            self.assertTrue(5 <= len(s.split()) <= 13, s)
            self.assertNotRegex(s, modules)
            self.assertNotRegex(s, r"\b(?:A|B)\b")
            self.assertNotRegex(
                s.casefold(),
                r"\b(first|second|order|strict|permissive|stage|answer|reverse)\b",
            )
            for msg in messages.flat:
                self.assertNotIn(msg.casefold(), s.casefold())

    def test_input_validation_and_stable_outputs(self):
        self.assertEqual(m.MARKERS, ("hazel", "hawthorn"))
        # The other release uses a list for its timing statistics diagnostic.
        self.assertIn("tuple", m.run("cProfile", "hazel", False, True)[-1])
        self.assertTrue(all("tuple" in s for s in m.NOTES["cProfile"][0]))
        for name in m.NAMES:
            for i, op in enumerate(m.operations(name, "hazel")):
                with self.assertRaises(m.ERRORS) as exc:
                    op()
                raw = str(exc.exception)
                klass = type(exc.exception).__name__
                clean = m.redact(name, raw)
                self.assertTrue(clean.strip())
                self.assertNotIn(name.casefold(), clean.casefold())
                self.assertNotIn(klass, clean)
                for marker, rev in product(m.MARKERS, (False, True)):
                    self.assertNotIn(marker, raw)
                    strict = i == int(rev)
                    self.assertEqual(
                        m.run(name, marker, rev, strict),
                        (2 - int(strict), klass, raw, clean),
                    )
        with self.assertRaises(KeyError):
            m.operations("unknown", "hazel")

    def test_inert_validation(self):
        count = atexit._ncallbacks()
        trace, profile = sys.gettrace(), sys.getprofile()
        with ExitStack() as stack:
            for target in (
                "builtins.open",
                "io.open",
                "os.open",
                "os.stat",
                "os.rename",
                "asyncio.events.get_event_loop",
                "threading.Thread.start",
                "curses.initscr",
                "subprocess.Popen",
                "socket.socket.connect",
            ):
                stack.enter_context(patch(target, side_effect=AssertionError(target)))
            for name, marker in product(m.NAMES, m.MARKERS):
                m.run(name, marker, False, False)
        self.assertEqual(count, atexit._ncallbacks())
        self.assertIs(trace, sys.gettrace())
        self.assertIs(profile, sys.getprofile())
