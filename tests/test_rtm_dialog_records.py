import unittest
from unittest.mock import patch

import rtm_dialog_records as records
import rtm_dialog_tool as tool


class DialogRecords(unittest.TestCase):
    def test_families_and_options(self):
        self.assertEqual(records.worlds("train"), tool.WORLDS)
        self.assertEqual(len(set().union(*records.FAMILIES.values())), 24)
        for tag, names in records.FAMILIES.items():
            self.assertEqual(len(records.worlds(tag)), 32)
            self.assertEqual(records.worlds(tag)[-1], (names[-1], "ignore", True))
        with self.assertRaises(ValueError):
            records.panel("C")

    def test_budget(self):
        with patch.object(tool, "new") as factory:
            outputs = ["", "left", "right"]
            factory.return_value.decode.side_effect = outputs
            s = records.start("A", 1)
            factory.assert_called_once_with(("euc_kr", "replace", True))
            with self.assertRaises(RuntimeError):
                s.second(0)
            with self.assertRaises(ValueError):
                s.first(-1)
            self.assertEqual(s.first(3), "left")
            with self.assertRaises(RuntimeError):
                s.first(0)
            with self.assertRaises(ValueError):
                s.second(8)
            self.assertEqual(s.second(0), "right")
            with self.assertRaises(RuntimeError):
                s.second(1)
            with self.assertRaises(RuntimeError):
                s.first(0)
            self.assertEqual(
                [
                    (c.args[0], c.kwargs["final"])
                    for c in factory.return_value.decode.call_args_list
                ],
                [(b"\r", False), (b"\x81", False), (b"", True)],
            )

    def test_validation(self):
        for invalid in (-1, 32, False):
            with self.assertRaises(ValueError):
                records.start("train", invalid)
        with patch.object(tool, "new") as factory:
            factory.return_value.decode.return_value = "leak"
            with self.assertRaises(RuntimeError):
                records.start("B", 7)

    def test_inconsistent_reference(self):
        with (
            patch.object(tool, "query", return_value=("leak", "end")),
            self.assertRaises(RuntimeError),
        ):
            records.panel("train")

        def oracle(world, prefix, chunks, final):
            if len(chunks) == 1:
                return "", "target"
            return "", chunks[1].hex(), "right"

        with (
            patch.object(tool, "query", side_effect=oracle),
            self.assertRaises(RuntimeError),
        ):
            records.panel("train")

    def test_weight_rows(self):
        # 1 unchanged, 3 option switches, 7 cross-codec matches, 21 other.
        for tag in records.FAMILIES:
            cases = records.worlds(tag)
            row = [records._weight(tag, cases[0], now) for now in cases]
            self.assertEqual(
                row[:5], [2, 1, 1, 1, 5] if tag == "B" else [32, 5, 5, 5, 2]
            )
            self.assertEqual(sum(row), 82)
            self.assertTrue(all(type(value) is int and value > 0 for value in row))

    def test_fresh_replay_and_online_agree(self):
        for tag in records.FAMILIES:
            data = records.panel(tag)
            self.assertEqual(len(data["first"]), 8)
            self.assertEqual(len(data["second"]), 8)
            self.assertEqual(len(data["labels"]), 32)
            self.assertEqual(len(data["weights"]), 32)
            for k, world in enumerate(records.worlds(tag)):
                reference = [
                    tool.query(world, tool.PREFIX, [text], final=True)[1]
                    for text in tool.TARGETS
                ]
                self.assertEqual(data["labels"][k], reference)
                self.assertEqual(len(data["weights"][k]), 32)
                self.assertEqual(sum(data["weights"][k]), 82)
                for i in range(8):
                    self.assertEqual(len(data["first"][i]), 32)
                    self.assertEqual(len(data["second"][i]), 8)
                    for j in range(8):
                        self.assertEqual(len(data["second"][i][j]), 32)
                        s = records.start(tag, k)
                        self.assertEqual(s.first(i), data["first"][i][k])
                        self.assertEqual(s.second(j), data["second"][i][j][k])
