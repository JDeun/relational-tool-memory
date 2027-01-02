"""Numerical, storage and dummy-column checks on synthetic CPU states."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from rtm_repair_memodaybytes_pack import pack, unpack


@unittest.skipIf(torch is None, "Requires PyTorch")
class BytesPackTest(unittest.TestCase):
    def test_signed_nibbles_odd_padding_dummy(self):
        x = torch.tensor([[-7.0, 7.0, -1.0, 1.0, -3.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        state = {"h": x, "skip": -x, "aux": torch.zeros(2, 1)}
        saved = pack(state)
        self.assertEqual(saved["h"].tolist(), [[0x79, 0x1F, 0x0D], [0, 0, 0]])
        self.assertEqual(saved["skip"].tolist(), [[0x97, 0xF1, 0x03], [0, 0, 0]])
        self.assertEqual(saved["aux"].tolist(), [[0], [0]])
        for size in (0, 1):
            decoded = unpack(saved, 5, size)
            for key, actual in decoded.items():
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual, state[key], atol=0, rtol=0)
        self.assertEqual(sum(v.nbytes for v in saved.values()), 2 * (3 + 3 + 1 + 12))

    def test_independent_scale_roundtrip_and_storage(self):
        rng = torch.Generator().manual_seed(37)
        for width, aux in ((8, 3), (33, 4), (1024, 256)):
            n = 7
            state = {}
            for key, d, multiplier in (
                ("h", width, 0.02),
                ("skip", width, 100),
                ("aux", aux, 1),
            ):
                x = torch.randn(d, n, generator=rng).T
                x *= torch.arange(n)[:, None] * multiplier
                state[key] = x
            saved = pack(state)
            actual = unpack(saved, width, aux)
            total = n * (12 + 2 * ((width + 1) // 2) + (aux + 1) // 2)
            self.assertEqual(sum(v.nbytes for v in saved.values()), total)
            self.assertEqual(
                sum(v.untyped_storage().nbytes() for v in saved.values()), total
            )
            for key, x in state.items():
                self.assertEqual(saved[key].dtype, torch.uint8)
                self.assertEqual(saved[key].shape, (n, (x.shape[-1] + 1) // 2))
                scale = saved[key + "_scale"]
                self.assertEqual(scale.dtype, torch.float32)
                self.assertEqual(scale.shape, (n, 1))
                self.assertTrue((scale > 0).all())
                expected = x.abs().amax(1, keepdim=True) / 7
                torch.testing.assert_close(scale[1:], expected[1:], rtol=0, atol=0)
                self.assertEqual(actual[key].device, x.device)
                self.assertEqual(actual[key].dtype, torch.float32)
                self.assertEqual(actual[key].shape, x.shape)
                error = (actual[key] - x).abs()
                self.assertTrue((error <= scale * 0.500001).all())
                self.assertTrue(torch.equal(actual[key][0], x[0]))

    def test_bad_shapes_and_types(self):
        state = {
            "h": torch.ones(2, 4),
            "skip": torch.ones(2, 4),
            "aux": torch.zeros(2, 1),
        }
        for bad in (
            {"h": state["h"].double()},
            {"skip": torch.ones(2, 3)},
            {"aux": torch.ones(3, 1)},
            {"extra": torch.ones(2, 4)},
        ):
            with self.assertRaises(ValueError):
                pack({**state, **bad})
        saved = pack(state)
        for bad in (
            {"skip": saved["skip"].float()},
            {"h_scale": torch.ones(2)},
            {"aux": torch.ones(1, 1, dtype=torch.uint8)},
        ):
            with self.assertRaises(ValueError):
                unpack({**saved, **bad}, 4, 0)
        for widths in ((0, 1), (6, 0), (4, -1), (4, 3)):
            with self.assertRaises(ValueError):
                unpack(saved, *widths)
