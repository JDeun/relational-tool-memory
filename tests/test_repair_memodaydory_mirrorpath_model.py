"""Toy backbone checks of the paired reflection and both component ablations."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_gappath_model import GapPath
    from rtm_repair_memodaydory_mirrorpath_model import MirrorPath
    from rtm_repair_memodaydory_toggle_model import Toggle
    from test_repair_memodaydory_equal_model import setup
    from test_repair_memodaydory_isolate_model import batch


@unittest.skipIf(torch is None, "requires torch")
class MirrorRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.shared = torch.tensor([True, True, False, False])
        self.mask = torch.tensor([True, True, False, True])

    def test_original_and_inherited_paths_are_unchanged(self):
        for dtype in (torch.float32, torch.float64):
            _, old, paths = setup(dtype)
            net = MirrorPath(old.c, old.w)
            args = self.ids, self.loc, paths["immediate"], self.shared, self.mask
            learned = Toggle(old.c, old.w).toggle(*args)
            gap = GapPath(old.c, old.w).gap_path(*args, "soft")
            for source, reference in (("learned", learned), ("gap", gap)):
                out = net.mirror_path(*args, source, "original")
                torch.testing.assert_close(out[:5], reference[:5], rtol=0, atol=0)
                if source == "gap":
                    torch.testing.assert_close(
                        (out[5], out[6], out[8]),
                        (gap[5], gap[8], gap[9]),
                        rtol=0,
                        atol=0,
                    )
                off = net.mirror_path(
                    *args[:-1], torch.zeros_like(self.mask), source, "reflection"
                )
                plain = old.equal(self.ids, self.loc, "plain", None, self.shared)
                torch.testing.assert_close(off[:4], plain, rtol=0, atol=0)
                for t in (off[4], off[6], off[7]):
                    self.assertFalse(t.any())
            torch.testing.assert_close(net.toggle(*args), learned, rtol=0, atol=0)
            torch.testing.assert_close(net.gap_path(*args, "soft"), gap, rtol=0, atol=0)

    def test_projection_and_actual_recurrent_input(self):
        observe = GapPath.finish
        trace = []

        def capture(self, original, loops, state=None, after=None):
            trace.append((original.clone(), loops, state.clone()))
            return observe(self, original, loops, state, after)

        pos = torch.arange(8), self.loc[:, 0]
        active = self.mask.repeat_interleave(2)
        for dtype in (torch.float32, torch.float64):
            _, old, paths = setup(dtype)
            net = MirrorPath(old.c, old.w)
            w = old.w
            head = w["lm_head.weight"]
            p = w["model.norm_f.weight"] * (head[1] - head[2])
            for source in ("learned", "gap"):
                first = None
                for mode in ("original", "reflection", "parallel", "outside"):
                    with (
                        self.subTest(dtype=dtype, source=source, mode=mode),
                        patch.object(GapPath, "finish", capture),
                    ):
                        out = net.mirror_path(
                            self.ids,
                            self.loc,
                            paths["immediate"],
                            self.shared,
                            self.mask,
                            source,
                            mode,
                        )
                        early, x, u, r, post, rank, probe, local = out[4:]
                        self.assertEqual(len(trace), 1)
                        original, loops, state = trace.pop()
                        self.assertEqual(loops, 1)
                        self.assertTrue(torch.equal(x, original[pos]))
                        self.assertTrue(torch.equal(probe, p))
                        self.assertFalse(u[~active].any())
                        self.assertFalse(r[~active].any())
                        if first is None:
                            first = x, u, r, rank, local[:3]
                            # Independent SVD reference for each pair's projector.
                            for i in range(4):
                                rows = slice(2 * i, 2 * i + 2)
                                axes = torch.cat((p[None], x[rows])).double()
                                proj = torch.linalg.pinv(axes) @ axes
                                self.assertEqual(
                                    rank[i].item(),
                                    torch.linalg.matrix_rank(axes).item(),
                                )
                                expected = u[rows].double() @ (
                                    2 * proj - torch.eye(8, dtype=torch.double)
                                )
                                torch.testing.assert_close(
                                    r[rows],
                                    expected.to(dtype),
                                    atol=2e-7 if dtype == torch.float32 else 1e-12,
                                    rtol=0,
                                )
                            self.assertTrue((u - r).abs().max() > 0)
                            torch.testing.assert_close(
                                local[1],
                                local[2],
                                atol=1e-6 if dtype == torch.float32 else 1e-12,
                                rtol=1e-6 if dtype == torch.float32 else 1e-12,
                            )
                        torch.testing.assert_close(
                            (x, u, r, rank, local[:3]), first, atol=0, rtol=0
                        )
                        delta = {
                            "original": u,
                            "reflection": r,
                            "parallel": (u + r) / 2,
                            "outside": (u - r) / 2,
                        }[mode]
                        original[pos] = torch.where(active[:, None], x + delta, x)
                        self.assertTrue(torch.equal(original, state))
                        self.assertTrue(torch.equal(post, state[pos]))
                        self.assertTrue(torch.equal(early, post - x))
                        expected = torch.stack(
                            [old._probe(a) for a in (x, x + u, x + r, post)]
                        )
                        torch.testing.assert_close(local, expected, rtol=0, atol=0)

    def test_reentry_validation_and_read_failure_recovery(self):
        _, old, paths = setup(torch.float32)
        net = MirrorPath(old.c, old.w)
        w = paths["immediate"]
        args = self.ids, self.loc, w, self.shared, self.mask, "learned", "parallel"
        expected = net.mirror_path(*args)
        for invalid in (
            (*args[:-2], "bad", "original"),
            (*args[:-1], "bad"),
            (*args[:4], self.mask.int(), *args[5:]),
            (*args[:2], w[:2], *args[3:]),
            (*args[:2], (w[0] * torch.nan, *w[1:]), *args[3:]),
            (*args[:2], (w[0].double(), *w[1:]), *args[3:]),
            (*args[:2], (*w[:2], -w[2]), *args[3:]),
        ):
            with self.assertRaises(ValueError):
                net.mirror_path(*invalid)
        with (
            patch.object(net, "_probe", side_effect=lambda _: net.mirror_path(*args)),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.mirror_path(*args)
        with (
            patch.object(net, "_probe", return_value=torch.full((8,), torch.nan)),
            self.assertRaises(ArithmeticError),
        ):
            net.mirror_path(*args)
        with (
            patch.dict(net.w, {"model.norm_f.weight": torch.zeros(8)}),
            self.assertRaises(ValueError),
        ):
            net.mirror_path(*args)
        for key in (
            "_mirror_request",
            "_mirror_trace",
            "_gap_request",
            "_gap_trace",
            "_enabled_rows",
            "_early",
            "_equal_rows",
            "_h42",
            "_marks",
            "_audit",
            "_edit",
        ):
            self.assertIsNone(getattr(net, key))
        torch.testing.assert_close(net.mirror_path(*args), expected, rtol=0, atol=0)
