"""Synthetic capture archives, independent of GPU and checkpoint availability."""

import io
import unittest

import numpy as np
from rtm_repair_memodayroute_pack import pack, unpack


def _captures():
    rng = np.random.default_rng(314)
    return [
        {
            "sample": np.arange(30, dtype=">i8")[j : j + 24 : 2],
            "codes": rng.normal(size=(4, 7, 9)).astype(np.float32)[:, :, ::-2],
            "slots": np.asfortranarray(rng.normal(size=(4, 5))),
            "scalar": np.array([-0.0, 0.0, 0.125][j], dtype=np.float16),
            "empty": np.zeros((0, 4), dtype=np.uint16),
        }
        for j in range(3)
    ]


class CaptureArchiveTest(unittest.TestCase):
    def assert_capture(self, result, source):
        self.assertEqual(set(result), set(source))
        for k, expected in source.items():
            value = result[k]
            self.assertEqual(value.shape, expected.shape)
            self.assertEqual(value.dtype, expected.dtype)
            self.assertEqual(value.tobytes(), expected.tobytes())

    def test_roundtrip_compressed_with_arbitrary_differences(self):
        captures = _captures()
        archive = io.BytesIO()
        np.savez_compressed(archive, **pack(captures))
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as arrays:
            for j in (2, 0, 1):
                self.assert_capture(unpack(arrays, np.int64(j)), captures[j])

    def test_no_aliasing_or_cross_branch_dependency(self):
        captures = _captures()
        arrays = pack(captures)
        for j in range(3):
            result = unpack(arrays, j)
            for k, x in result.items():
                self.assertFalse(np.shares_memory(x, captures[j][k]))
                self.assertFalse(np.shares_memory(x, arrays["base_" + k]))
                x.fill(0)
        arrays["xor1_scalar"][:] = 255
        self.assert_capture(unpack(arrays, 0), captures[0])
        self.assert_capture(unpack(arrays, 2), captures[2])
        with self.assertRaises(ValueError):
            unpack(arrays, 1)
        old = captures[0]["slots"].copy()
        captures[0]["slots"].fill(5)
        np.testing.assert_array_equal(unpack(arrays, 0)["slots"], old)

    def test_malformed_inputs(self):
        captures = _captures()
        with self.assertRaises(ValueError):
            pack(captures[:2])
        with self.assertRaises(ValueError):
            pack([*captures[:2], {"sample": captures[2]["sample"]}])
        for bad in (np.zeros(12, dtype=np.int16), np.zeros((4, 3), dtype=">i8")):
            with self.assertRaises(ValueError):
                pack([*captures[:2], {**captures[2], "sample": bad}])
        for x in (np.nan, np.inf, 1j, object(), True):
            with self.assertRaises(ValueError):
                pack([{"x": np.array(x)}] * 3)
        arrays = pack(captures)
        for j in (-1, 3, True, 0.5):
            with self.assertRaises(ValueError):
                unpack(arrays, j)
        for bad in (np.zeros(2, np.int8), np.zeros(1, np.uint8)):
            with self.assertRaises(ValueError):
                unpack({**arrays, "xor2_scalar": bad}, 2)
        del arrays["xor2_sample"]
        with self.assertRaises(ValueError):
            unpack(arrays, 0)

    def test_sparse_deltas_deflate(self):
        rng = np.random.default_rng(90)
        base = rng.standard_normal((4096, 64), dtype=np.float32)
        captures = [{"logits": base.copy()} for _ in range(3)]
        for j in (1, 2):
            captures[j]["logits"][j::32] *= -1
        archive = io.BytesIO()
        np.savez_compressed(archive, **pack(captures))
        self.assertLess(archive.tell(), 1.1 * base.nbytes)


if __name__ == "__main__":
    unittest.main()
