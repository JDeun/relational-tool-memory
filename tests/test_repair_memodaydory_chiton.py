import unittest

import rtm_repair_memodaydory_chiton as f
import torch


class Chiton(unittest.TestCase):
    def setUp(self):
        self.history, self.query = f.sample(f.schedule(4207001, 1)[0], 3, 4)

    def test_pack(self):
        state = f.scan(self.history)
        self.assertTrue(torch.equal(f.pack(*f.unpack(state)), state))
        self.assertEqual(state.size(1), 9)

    def test_bitwise(self):
        metric = f.error(
            torch.tensor([[0.0]], dtype=f.D), torch.tensor([[-0.0]], dtype=f.D)
        )
        self.assertEqual(metric["bits"], 0)
        self.assertEqual(metric["within"], 1)

    def test_qr_and_downdate(self):
        kept = self.history[:, 1:]
        for direct in (False, True):
            state = f.scan(self.history, direct)
            removed = f.change(state, self.history[:, 0], True, direct)
            torch.testing.assert_close(removed, f.qr(kept), rtol=0, atol=1e-11)
            torch.testing.assert_close(
                f.change(removed, self.history[:, 0], direct=direct),
                state,
                rtol=0,
                atol=1e-11,
            )

    def test_invalid_removal(self):
        with self.assertRaises(ValueError):
            f.change(f.prior(1), torch.ones(1, 4, dtype=f.D), remove=True)

    def test_prior(self):
        values = f.decode(f.prior(3), self.query)
        self.assertTrue(values.prediction.all())
        self.assertTrue((values.mean == 0).all())

    def test_small_replay(self):
        row = f.evaluate(self.history, self.query, (2,))["2"]
        self.assertEqual(row["delete"]["checks"]["update"]["positive"], 3)
        self.assertEqual(
            row["reapply"]["vs_own_original"]["replay"]["state"]["bits"], 3
        )
