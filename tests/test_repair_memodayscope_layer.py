"""Exercise the value-blind selector and the independent delivery-day writers."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodayscope_layer as layer


class Tail:
    width = 8

    def __init__(self):
        self.head = torch.nn.Parameter(torch.eye(8), requires_grad=False)

    def replay(self, h, skip, aux):
        return h.tanh() + skip + aux / 4

    def project(self, final):
        return final @ self.head.T

    def external(self, final, change):
        return self.project(final + change)

    def capture(self, h, skip, aux):
        final = self.replay(h, skip, aux)
        return {
            "h": h,
            "skip": skip,
            "aux": aux,
            "final": final,
            "logits": self.project(final),
        }


def _flat(value):
    if torch.is_tensor(value):
        return value.flatten()
    return torch.cat([p.flatten() for p in value.parameters()])


@unittest.skipIf(torch is None, "Requires PyTorch")
class TestScopeLayer(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(layer.baseline, "STEPS", 3))
        self.enterContext(patch.object(layer.baseline, "BATCH", 16))
        self.enterContext(torch.no_grad())
        self.tail = Tail()
        g = torch.Generator().manual_seed(183)
        self.a, self.b = (
            self.tail.capture(*(torch.randn(128, 8, generator=g) for _ in range(3)))
            for _ in range(2)
        )
        self.pairs = (torch.arange(32)[:, None] + torch.tensor([0, 3])) % 8
        self.y = self.pairs[:, torch.arange(128) % 2].T.contiguous()

    def fit(self, mode, pairs=None, y=None):
        return layer.fit(
            self.tail,
            self.a,
            self.b,
            self.pairs if pairs is None else pairs,
            self.y if y is None else y,
            417,
            mode,
        )

    def test_fit_inside_no_grad_uses_only_appropriate_supervision(self):
        self.assertEqual(layer.ROUTES, ("steer", "linearH", "mlp", "linearF"))
        self.assertEqual(layer.WRITES, ("internal", "external", "direct"))
        original = self.tail.head.clone()
        for mode in layer.ROUTES + layer.WRITES:
            with self.subTest(mode=mode):
                torch.manual_seed(417)
                if mode == "mlp":
                    initial = layer.baseline.Binding(8, True)
                else:
                    initial = (
                        torch.randn((8, 8) if mode in layer.WRITES else (8,)) * 0.01
                    )
                trained, history = self.fit(mode)
                self.assertFalse(torch.is_grad_enabled())
                self.assertEqual(history.shape, (3,))
                self.assertTrue(torch.isfinite(history).all())
                self.assertFalse(history.requires_grad)
                if mode == "mlp":
                    self.assertFalse(trained.training)
                    self.assertFalse(any(p.requires_grad for p in trained.parameters()))
                else:
                    self.assertEqual(trained.shape, initial.shape)
                    self.assertFalse(trained.requires_grad)
                self.assertGreater(
                    (_flat(trained) - _flat(initial)).abs().max().item(), 1e-5
                )
                if mode in layer.ROUTES:
                    # Remap every day while retaining the source of each label.
                    other, curve = self.fit(
                        mode, (self.pairs + 2) % 8, (self.y + 2) % 8
                    )
                else:
                    # Reverse every source label without changing the written day.
                    other, curve = self.fit(mode, self.pairs.flip(1))
                torch.testing.assert_close(_flat(trained), _flat(other), rtol=0, atol=0)
                torch.testing.assert_close(history, curve, rtol=0, atol=0)
        torch.testing.assert_close(self.tail.head, original, rtol=0, atol=0)
        self.assertIsNone(self.tail.head.grad)

    def test_direction_and_readout_reversal(self):
        a, b = self.a, self.b
        weights = {mode: self.fit(mode)[0] for mode in layer.ROUTES}
        centers = {k: (a[k] - b[k]).mean(0) for k in ("h", "final")}
        scores, logits, changes = layer.evaluated(self.tail, a, b, weights, centers)
        self.assertEqual(scores.shape, (5, 128))
        for j, rec in enumerate((a, b)):
            shift = rec["h"].norm(dim=1, keepdim=True) / 8**0.5 * weights["steer"]
            torch.testing.assert_close(changes[j], shift)
            expected = self.tail.replay(rec["h"] + shift, rec["skip"], rec["aux"])
            torch.testing.assert_close(logits[j], expected)
        for j, (left, right) in enumerate(
            ((logits[0], logits[1]), (a["logits"], b["logits"]))
        ):
            torch.testing.assert_close(
                scores[j], (left - right)[:, 0] - (left - right)[:, 1]
            )
        for key, row in (("h", 2), ("final", 4)):
            z = a[key] - b[key] - centers[key]
            unit = torch.nn.functional.normalize(z, dim=1)
            torch.testing.assert_close(
                scores[row], unit @ weights["linear" + key[0].upper()]
            )
            if key == "h":
                torch.testing.assert_close(
                    scores[3], weights["mlp"].score(unit * 8**0.5)
                )
        swapped = layer.read_source(self.tail, b, a, weights["steer"])
        for actual, expected in zip(
            swapped, (-scores[0], logits.flip(0), changes.flip(0)), strict=True
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(layer.normalized(centers["h"][None], centers["h"]).any())

    def test_all_days_at_all_three_sites(self):
        values = torch.eye(8)
        for path in layer.WRITES:
            with self.subTest(path=path):
                rec = self.a
                all_scores = layer.all_days(self.tail, rec, values, path)
                self.assertEqual(all_scores.shape, (128, 8, 8))
                features = rec["h" if path == "internal" else "final"]
                edits = features.norm(dim=1)[:, None, None] * values / 8**0.5
                if path == "internal":
                    expected = self.tail.replay(
                        features[:, None] + edits,
                        rec["skip"][:, None],
                        rec["aux"][:, None],
                    )
                elif path == "external":
                    expected = features[:, None] + edits
                else:
                    expected = edits
                torch.testing.assert_close(all_scores, expected)

    def test_recompute_corrupted_then_restored_supplier(self):
        h = torch.full((67, 8), 0.4)
        rec = self.tail.capture(h, torch.zeros_like(h), torch.zeros_like(h))
        weights = {"internal": torch.eye(8)}
        margin = torch.arange(67) % 3 - 1
        changed = self.pairs.clone()
        changed[:, 1] = (changed[:, 1] + 1) % 8
        selected = layer.lookup(margin[:32], self.pairs)
        torch.testing.assert_close(
            selected, self.pairs[torch.arange(32), (margin[:32] < 0).long()]
        )
        days = layer.all_days(self.tail, rec, weights["internal"], "internal")
        outputs = []
        for pair in (self.pairs, changed, self.pairs.clone()):
            direct = layer.replace(self.tail, rec, weights, margin, pair)
            day = pair[:, (margin < 0).long()].T
            torch.testing.assert_close(direct, days[torch.arange(67)[:, None], day])
            torch.testing.assert_close(direct.argmax(-1), day)
            outputs.append(direct)
        changed_rows = (outputs[0] != outputs[1]).any(-1)
        torch.testing.assert_close(changed_rows, (margin < 0)[:, None].expand(-1, 32))
        torch.testing.assert_close(outputs[0], outputs[2], atol=0, rtol=0)

    def test_bad_training_inputs_and_unknown_paths(self):
        p, y = self.pairs, self.y
        inconsistent = y.clone()
        inconsistent[0, 0] = p[0, 1]
        for pairs, labels in (
            (p[:-1], y),
            (p, y[:-1]),
            (p, inconsistent),
            (p, (y + 1) % 8),
            (p[:, [0, 0]], y),
            (p.float(), y),
            (p, y.float()),
            (p - 1, y - 1),
            (p + 1, y + 1),
        ):
            with self.assertRaises(ValueError):
                self.fit("steer", pairs, labels)
        with self.assertRaises(ValueError):
            self.fit("unknown")
        with self.assertRaises(ValueError):
            layer.write(self.tail, self.a, torch.eye(8), y[:, 0], "unknown")
