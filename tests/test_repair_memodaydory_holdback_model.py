"""Toy 52-layer tests of a single deferred paired intervention."""

import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_holdback_model import Holdback
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_routereplay import sample
    from test_repair_memodaydory_agree_model import setup
    from test_repair_memodaydory_isolate_model import batch


def model(dtype):
    small, w, bounded, _ = setup(dtype, full_depth=True)
    cfg, weights = small.c, small.w
    # Use a nontrivial final attention layer so a late write is distinguishable
    # from simply adding the same vector immediately before normalization.
    for j in range(44, 52):
        src = 7 if j == 51 else 8
        prefix = f"model.layers.{src}."
        cfg["layer_types"].append(cfg["layer_types"][src])
        cfg["n_output_layers"] += 1
        weights.update(
            {
                f"model.layers.{j}." + key[len(prefix) :]: v
                for key, v in weights.items()
                if key.startswith(prefix)
            }
        )
    return Holdback(cfg, weights), w, bounded


def reference(net, ids, loc, policy, w):
    """Unshared recurrent forward. Inject before block 51 or after its output."""
    rows = torch.arange(8)
    ends = loc[:, 0]
    head = net.w["lm_head.weight"][[1, 2]].T

    class Full(Dory):
        def layer(self, x, j, cond=None):
            if j == 51 and policy.startswith("late"):
                x = x.clone()
                x[rows, ends] += self.delta
            out = super().layer(x, j, cond)
            if j == 42:
                h = self.h42 = out[rows, ends]
                rms = (h.square().mean(1) + self.c["rms_norm_eps"]).sqrt()
                logits = (h / rms[:, None] * self.w["model.norm_f.weight"]) @ head
                probe = logits[:, 0] - logits[:, 1]
                self.delta = torch.empty_like(h)
                self.diag = h.new_empty(8, 6)
                for i in range(0, 8, 2):
                    diff = (h[i] - h[i + 1]) / 2
                    length = float(diff.norm())
                    cap = 0.05 * min(float(h[i].norm()), float(h[i + 1].norm()))
                    gap = abs(float(probe[i]) - float(probe[i + 1]))
                    coef = gap / (gap + math.log(3))
                    if length > cap:
                        diff = diff * (cap / length)
                    self.delta[i] = (-coef if policy == "lateReverse" else coef) * diff
                    self.delta[i + 1] = -self.delta[i]
                    used = float(self.delta[i].norm())
                    for k in (i, i + 1):
                        self.diag[k] = h.new_tensor(
                            [probe[k], coef, cap, length, used, used / max(cap, 1e-30)]
                        )
            if j == 51 and policy.startswith("tail"):
                out[rows, ends] += self.delta
            return out

    full = Full(net.c, net.w, backend=recurrent)
    x = full.encode(ids)
    state = x.clone()
    if policy in ("late", "lateReverse"):
        for i in range(8):
            h = x[i, ends[i]]
            feat = torch.cat((h / h.norm(), h.new_ones(1)))
            step = (feat @ w[0]) @ w[1]
            state[i, ends[i]] += step * min(
                1, 0.05 * float(h.norm()) / max(1e-12, float(step.norm()))
            )
    z = full.finish(x, 1, state)
    logits = z[rows, ends] @ head
    scores = logits[:, 0] - logits[:, 1]
    if policy == "tailBound":
        for i in range(8):
            peer = i - 1 if i % 2 else i + 1
            h = x[i, ends[i]]
            diff = x[i, loc[i, 1]] - x[peer, loc[peer, 1]]
            feat = torch.cat(
                (h / h.norm(), diff / max(1e-12, float(diff.norm())), h.new_ones(1))
            )
            change = float(feat @ w[0][:, 0])
            limit = 0.05 * float(w[2].item()) * float(h.norm())
            scores[i] += min(limit, max(-limit, change))
    return scores, full.delta, full.diag, full.h42


@unittest.skipIf(torch is None, "requires torch")
class DeferredWrite(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()

    def test_unshared_reference_all_paths(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            net, w, bounded = model(dtype)
            for policy, params in (
                ("late", w),
                ("latePlain", None),
                ("lateReverse", w),
                ("tailPlain", None),
                ("tailBound", bounded),
            ):
                with self.subTest(dtype=dtype, policy=policy):
                    args = self.ids, self.loc, policy, params
                    result = net.holdback(*args)
                    torch.testing.assert_close(
                        result, reference(net, *args), rtol=tol, atol=tol
                    )
                    self.assertEqual(
                        [tuple(t.shape) for t in result], [(8,), (8, 8), (8, 6), (8, 8)]
                    )
                    self.assertTrue(all(t.dtype == dtype for t in result))

    def test_one_pass_and_no_changes_before_50(self):
        net, w, _ = model(torch.float64)
        args = self.ids, self.loc
        snapshots = {}
        original = net.layer

        def layer(x, j, cond=None):
            out = original(x, j, cond)
            if j >= 42:
                snapshots[j] = out.clone()
            return out

        with patch.object(net, "layer", side_effect=layer):
            net.isolate(*args, "memory", w)
        before = snapshots.copy()
        with (
            patch.object(net, "layer", side_effect=layer) as layers,
            patch.object(net, "prepare", wraps=net.prepare) as prepare,
            patch.object(net, "encode", wraps=net.encode) as encode,
            patch.object(net, "finish", wraps=net.finish) as finish,
        ):
            _, delta, _, h42 = net.holdback(*args, "late", w)
        for op in (prepare, encode, finish):
            op.assert_called_once()
        self.assertEqual([c.args[1] for c in layers.call_args_list], list(range(52)))
        pos = torch.arange(8), self.loc[:, 0]
        torch.testing.assert_close(h42, before[42][pos], atol=0, rtol=0)
        for j in range(42, 50):
            torch.testing.assert_close(snapshots[j], before[j], atol=0, rtol=0)
        want = before[50].clone()
        want[pos] += delta
        torch.testing.assert_close(snapshots[50], want, atol=0, rtol=0)
        self.assertGreater(float(delta.abs().max()), 0)
        self.assertFalse(torch.equal(snapshots[51][pos], before[51][pos] + delta))

    def test_frozen_path_equivalence_and_reverse(self):
        net, w, bounded = model(torch.float32)
        args = self.ids, self.loc
        gated = net.isolate(*args, "gated", w)
        late = net.holdback(*args, "late", w)
        reverse = net.holdback(*args, "lateReverse", w)
        torch.testing.assert_close(late[1:3], gated[1:], atol=0, rtol=0)
        torch.testing.assert_close(reverse[1:], (-late[1], *late[2:]), atol=0, rtol=0)
        self.assertTrue((reverse[2][:, 1] >= 0).all())
        plain = net.isolate(*args, "plain")
        delayed = net.holdback(*args, "latePlain")
        tail = net.holdback(*args, "tailPlain")
        direct = net.holdback(*args, "tailBound", bounded)
        torch.testing.assert_close(plain[1:], tail[1:3], atol=0, rtol=0)
        for path in (delayed, direct):
            torch.testing.assert_close(path[1:], tail[1:], atol=0, rtol=0)
        zero = (torch.zeros_like(w[0]), *w[1:])
        torch.testing.assert_close(
            net.isolate(*args, "readout", zero), tail[:3], atol=0, rtol=0
        )
        base = net.isolate(*args, "base")[0]
        bound = net.isolate(*args, "boundedX", bounded)[0]
        torch.testing.assert_close(
            direct[0] - tail[0], bound - base, atol=1e-6, rtol=1e-5
        )

    def test_cleanup_after_reentry_and_failed_tail(self):
        net, w, _ = model(torch.float64)
        args = self.ids, self.loc
        first = net.holdback(*args, "late", w)
        tokens, marks, _ = sample()
        original = net.agree(tokens, marks, "signed")
        with (
            patch.object(
                net, "_probe", side_effect=lambda _: net.holdback(*args, "late", w)
            ),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.holdback(*args, "late", w)
        with (
            patch.object(
                net,
                "_probe",
                side_effect=[torch.ones(8, dtype=torch.float64), RuntimeError("stop")],
            ),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            net.holdback(*args, "tailPlain")
        for field in (
            "_held",
            "_h42",
            "_marks",
            "_encoded",
            "_edit",
            "_audit",
            "_unedited",
            "_routing",
            "_agreement",
        ):
            self.assertIsNone(getattr(net, field))
        self.assertFalse(net._applied)
        torch.testing.assert_close(
            net.agree(tokens, marks, "signed"), original, rtol=0, atol=0
        )
        torch.testing.assert_close(
            net.holdback(*args, "late", w), first, rtol=0, atol=0
        )

    def test_malformed_paths_and_pairs(self):
        net, w, bounded = model(torch.float64)
        t, m = self.ids, self.loc
        bad = m.clone()
        bad[1, 2] -= 1
        for args in (
            (t, bad, "late", w),
            (t, m.int(), "late", w),
            (t[:6], m[:6], "late", w),
            (t, m, "late", None),
            (t, m, "lateReverse", bounded),
            (t, m, "latePlain", w),
            (t, m, "tailBound", w),
            (t, m, "tailPlain", bounded),
            (t, m, "gated", w),
        ):
            with self.assertRaises(ValueError):
                net.holdback(*args)
        net.c["layer_types"].pop()
        with self.assertRaises(ValueError):
            net.holdback(t, m, "late", w)
