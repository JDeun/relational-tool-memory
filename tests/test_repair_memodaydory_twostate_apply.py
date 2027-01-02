"""Synthetic compact versus full-prefill checks for the two-state paths."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_pair as pair
    import rtm_repair_memodaydory_twostate_apply as reader
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_model import Dory
    from test_repair_memodaydory_compact import toy


def reference(net, tok, marks, arm, weights):
    """Use untrimmed tokens and reconstruct each transformed row individually."""
    if arm in pair.ARMS[:5]:
        return pair.apply(
            net, tok, marks, arm, None if weights is None else weights[:2]
        )
    w, v, mu = weights
    pos = core.positions(marks)
    x = net.encode(tok)
    internal = arm in ("rowRTM", "pairRTM", "pairNoRelation")
    if not internal:
        z = net.finish(x, 1, x)
    state = z if arm in ("rowZ", "pairZ") else x
    feat = core.features(state, pos)
    out = feat.clone()
    for j, u in enumerate(feat[:, :8]):
        center = (u + feat[j ^ 1, :8]) / 2 if arm.startswith("pair") else u
        residual = center - mu
        out[j, :8] = residual / residual.norm().clamp_min(1e-12) + (u - center)
    if arm == "pairNoRelation":
        out[:, 8:16] = 0
    if internal:
        change = core.writer(x, pos, out, (w, v))
        return core.margin(net, net.finish(x, 1, core.shifted(x, pos, change)), pos)
    if arm == "pairStrongX":
        out = 1.5 * out - 0.5 * out[[1, 0, 3, 2]]
    return core.margin(net, z, pos) + (out @ w).squeeze(-1)


@unittest.skipIf(torch is None, "requires torch")
class TwoStateApply(unittest.TestCase):
    def test_full_prefill_equivalence(self):
        cfg, weights, params = toy(torch.float32)
        compact, full = Compact(cfg, weights), Dory(cfg, weights)
        tok = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, 0],
                [1, 2, 3, 4, 8, 6, 7, 0],
                [1, 8, 9, 2, 4, 5, 0, 0],
                [1, 8, 9, 2, 4, 5, 0, 0],
            ]
        )
        marks = torch.tensor([[6, 1, 2], [6, 2, 1], [5, 1, 2], [5, 2, 1]])
        mu = torch.linspace(-0.2, 0.3, 8)
        self.assertEqual(len(set(reader.ARMS)), 13)
        with torch.no_grad(), patch.object(core, "YN", (4, 15)):
            for arm in reader.ARMS:
                with self.subTest(arm=arm):
                    if arm == "base":
                        w = None
                    elif arm in ("rtm", "rowRTM", "pairRTM", "pairNoRelation"):
                        w = (*params["rtm"], mu)
                    else:
                        tag = "directZ" if arm.endswith("Z") else "directX"
                        w = (*params[tag], torch.eye(1), mu)
                    actual = reader.apply(compact, tok, marks, arm, w)
                    expected = reference(full, tok, marks, arm, w)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                    self.assertLess(compact.n_unique, compact.n_valid)

    def test_zero_center_and_swaps(self):
        feat = torch.tensor([[1.0, 2, 4, 1, 1], [3.0, 0, -4, -1, 1]])
        before = feat.clone()
        mu = torch.tensor([2.0, 1])
        paired = reader.transform(feat, mu, "pair")
        torch.testing.assert_close(paired[:, :2], feat[:, :2] - mu)
        row = reader.transform(feat, feat[0, :2], "row")
        torch.testing.assert_close(row[0, :2], torch.zeros(2))
        for mode in ("row", "pair"):
            out = reader.transform(feat, mu, mode)
            torch.testing.assert_close(out[:, 2:], before[:, 2:])
            torch.testing.assert_close(
                reader.transform(feat.flip(0), mu, mode), out.flip(0)
            )
        torch.testing.assert_close(feat, before)

    def test_invalid_inputs(self):
        f, mu = torch.ones(2, 5), torch.zeros(2)
        for args in ((f[:1], mu, "pair"), (f, mu[:1], "row"), (f, mu, "unknown")):
            with self.assertRaises(ValueError):
                reader.transform(*args)
        for arm, weights in (("unknown", None), ("base", (f,)), ("pairRTM", None)):
            with self.assertRaises(ValueError):
                reader.apply(None, None, None, arm, weights)
