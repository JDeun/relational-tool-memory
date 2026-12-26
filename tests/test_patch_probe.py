"""Test the isolated endpoint intervention using only synthetic reference inputs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_patch_probe as task


class ReferenceProbeTest(unittest.TestCase):
    def test_only_first_routed_endpoint_changed(self):
        data = task.probe()
        self.assertEqual(set(data), {"state", "witness", "wires"})
        self.assertIn(data["witness"].dtype.kind, "iu")
        self.assertEqual(data["wires"].dtype.kind, "U")
        self.assertEqual(data["wires"].shape, (4, 2, 3))
        expected = np.zeros((4, 2, 3, 2), int)
        expected[:, 0, 1, 1] = 1
        expected[:, 1, 1, 0] = 1
        np.testing.assert_array_equal(data["state"], expected)
        np.testing.assert_array_equal(data["witness"], np.tile([0, 1], (4, 1)))
        for i, name in enumerate(("zlib", "csv", "struct", "datetime")):
            reference = task.codec.record(name, 31)
            for j, t in np.ndindex(2, 3):
                wire = bytes.fromhex(data["wires"][i, j, t])
                self.assertEqual(
                    task.codec.decode(name, int(expected[i, j, t, 0]), wire), reference
                )
        np.testing.assert_array_equal(data["wires"][:, :, 0], data["wires"][:, :, 2])
        rerun = task.probe()
        for key in data:
            np.testing.assert_array_equal(rerun[key], data[key])

    def test_only_reference_record_and_fresh_rollback_encodes(self):
        def fake_record(name, index):
            self.assertEqual(index, 31)
            return (name, "test", "sample")

        def fake_encode(name, version, value):
            self.assertEqual(value, (name, "test", "sample"))
            return name.encode() + bytes([version])

        with (
            patch.object(task.codec, "record", side_effect=fake_record),
            patch.object(task.codec, "encode", side_effect=fake_encode) as enc,
        ):
            task.probe()
        expected = [(n, v) for n in task.FAMILIES for v in (0, 0, 0, 0, 1, 0)]
        self.assertEqual([c.args[:2] for c in enc.call_args_list], expected)

    def test_ambiguous_wires_and_failed_rollback(self):
        with (
            patch.object(task.codec, "encode", return_value=b"same"),
            self.assertRaisesRegex(ValueError, "identify"),
        ):
            task.probe()
        with (
            patch.object(task.codec, "encode", side_effect=[b"A", b"A", b"B"]),
            self.assertRaisesRegex(ValueError, "rollback"),
        ):
            task.probe()
