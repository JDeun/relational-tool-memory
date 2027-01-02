import json
import unittest
from unittest.mock import patch

import rtm_dialog_tool as tool


class DialogTool(unittest.TestCase):
    world = ("utf-8", "replace", True)

    def test_index_layout(self):
        self.assertEqual(len(set(tool.WORLDS)), 32)
        self.assertEqual(tool.WORLDS[0], ("utf-8", "replace", False))
        self.assertEqual(tool.WORLDS[3], ("utf-8", "ignore", True))
        self.assertEqual(tool.WORLDS[-1], ("cp1252", "ignore", True))
        self.assertEqual(tuple(map(len, tool.TARGETS)), (8, 9))

    def test_one_call_each(self):
        with patch.object(tool, "new") as factory:
            seen = []

            def remember(chunk, final):
                seen.append((chunk, final))
                return str(len(seen))

            factory.return_value.decode.side_effect = remember
            self.assertEqual(
                tool.query(self.world, b"P", iter([b"", b"A", b"B"]), True),
                ("1", "2", "3", "4"),
            )
            self.assertEqual(
                seen, [(b"P", False), (b"", False), (b"A", False), (b"B", True)]
            )
            factory.assert_called_once_with(self.world)

    def test_final_only_on_last_explicit_chunk(self):
        self.assertEqual(tool.query(self.world, b"\r", [], final=True), ("",))
        self.assertEqual(tool.query(self.world, b"\r", [b""]), ("", ""))
        self.assertEqual(tool.query(self.world, b"\r", [b""], True), ("", "\n"))
        self.assertEqual(
            tool.query(self.world, b"\xed", [b"\x95", b"\x9c"], True),
            ("", "", "한"),
        )

    def test_fresh_sessions(self):
        a = tool.new(self.world)
        b = tool.new(self.world)
        self.assertEqual(a.decode(b"\r"), "")
        self.assertEqual(b.decode(b"X"), "X")
        self.assertEqual(a.decode(b"X"), "\nX")
        self.assertEqual(tool.query(self.world, b"\r", [b"X"]), ("", "\nX"))
        self.assertEqual(tool.query(self.world, b"", [b"X"]), ("", "X"))

    def test_error_policy_and_translation(self):
        self.assertEqual(tool.query(self.world, b"", [b"\xff"]), ("", "\ufffd"))
        other = ("utf-8", "ignore", False)
        self.assertEqual(tool.query(other, b"\r", [b"\xffX"]), ("", "\rX"))

    def test_control_outputs(self):
        controls = tool.witnesses()
        self.assertEqual(json.loads(json.dumps(controls)), controls)
        bom = controls["bom_newline"]
        self.assertEqual((bom["prefix_classes"], bom["response_classes"]), (1, 4))
        self.assertEqual(
            {tuple(out[1]) for out in bom["codepoints"]},
            {(65279, 13, 88), (65279, 10, 88), (13, 88), (10, 88)},
        )
        self.assertEqual(
            controls["sig_partial_final"], {"ef": [[], []], "efbb": [[], []]}
        )
        self.assertEqual(controls["ascii_continuations"], {"count": 5, "same": 5})
        state = controls["translated_pending_cr"]
        self.assertEqual(state["lf"], [[[], [10]], [[], [10]]])
        self.assertEqual(state["x"], [[[], [88]], [[], [10, 88]]])

    def test_reject_flat_bytes_or_nonbytes(self):
        for bad in (b"AB", ["not a chunk"]):
            with self.assertRaises(TypeError):
                tool.query(self.world, b"", bad)
