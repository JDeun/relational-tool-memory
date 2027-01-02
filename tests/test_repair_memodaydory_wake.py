"""One off-grid synthetic WAKE case, no benchmark inputs or checkpoints."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_wake as wake


@unittest.skipIf(torch is None, "requires torch")
class WakeTest(unittest.TestCase):
    def test_one_synthetic_prefix(self):
        seed, rows, width = 43, 3, 6
        report = wake.trial(seed, rows, width)
        tally = wake.summarize([report])
        self.assertEqual(tally["allReplayed"], 1)
        self.assertEqual(tally["excludeAsDirectTie"], 1)
        self.assertEqual(tally["signedMlpSlots"], 4 * rows * width)
        self.assertEqual(tally["laterSlotsPerStage"], rows * (width - 1))
        self.assertEqual(tally["signedMlpTokens"], tally["directSignedMlpTokens"])
        self.assertGreater(tally["signedMlpTokensSaved"], 0)
        self.assertGreater(tally["bestConstantMaxError"], wake.TOL)
        self.assertGreater(tally["flipMaxReadDelta"], wake.TOL)
        self.assertEqual(report["arms"]["base"]["mlpTokens"], [rows * width] * 2)

        cfg, weights, ids = wake.fixture(seed, rows, width)
        net = wake.Dory(cfg, weights, wake.recurrent)
        first = wake.prefix(net, ids, 1)
        with patch.object(net, "layer", wraps=net.layer) as calls:
            full = wake.route(net, first, 1, selective=True, packed=False)
        for j, expected in zip((1, 3), full.masks, strict=True):
            actual = [
                call.args[0] for call in calls.call_args_list if call.args[1] == j
            ]
            self.assertEqual(len(actual), int(expected.sum()))
            self.assertTrue(all(x.shape == (1, 1, 8) for x in actual))
        # Appending a suffix cannot influence any earlier gate or hidden state.
        short = wake.route(
            net, wake.prefix(net, ids[:, :-2], 1), 1, selective=True, packed=False
        )
        self.assertTrue(torch.equal(short.masks, full.masks[:, :, :-2]))
        torch.testing.assert_close(
            short.layer2, full.layer2[:, :-2], atol=1e-12, rtol=0
        )
        # The all-enabled zero-write control is the native five-layer prefix.
        plain = wake.route(
            net, wake.prefix(net, ids, 0), 0, selective=False, packed=False
        )
        torch.testing.assert_close(
            plain.read, net.encode(ids)[:, -1], atol=1e-12, rtol=0
        )
