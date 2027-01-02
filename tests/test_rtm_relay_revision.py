import unittest

import numpy as np
import torch
from rtm_relay_extra import run
from rtm_relay_models import Direct, EvidenceWrite, Recurrent, encode
from rtm_relay_protocol import Evidence
from rtm_relay_revision import Once, Revision, Shift, write
from rtm_relay_update import VARIANTS, train
from rtm_relay_world import World


class RevisionCheck(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(623)
        self.e = Evidence(
            rng.integers(4, size=(16, 2)),
            rng.integers(4, size=(16, 6, 3)),
            rng.integers(2, size=(16, 2, 3)),
        )
        self.x = encode(self.e)

    def test_once(self):
        a = Recurrent()
        b = Once()
        b.load_state_dict(a.state_dict())
        count = []
        hook = b.cell.register_forward_hook(lambda *args: count.append(1))
        w, p, _ = b(*self.x)
        hook.remove()
        self.assertEqual(count, [1])
        u, v, _ = a(*self.x, mode="erase")
        torch.testing.assert_close(w, u)
        torch.testing.assert_close(p, v)

    def test_zero_change(self):
        a = Direct()
        b = Shift()
        b.log_odds.data.fill_(-80)
        w, p, _ = b(*self.x)
        u, v, _ = a(*self.x)
        torch.testing.assert_close(w, u)
        torch.testing.assert_close(p, v)

    def test_initial_update(self):
        model = Revision()
        w, p, s = model(*self.x)
        action = torch.arange(16) % 6
        y = torch.arange(16) % 4
        out, z = write(model, "learn", self.x, (w, p, s), action, y)
        ref, t = EvidenceWrite()(w, p, action, y)
        torch.testing.assert_close(out, ref)
        torch.testing.assert_close(z, t)

    def test_joint_training(self):
        rng = np.random.default_rng(532)
        w = World(
            self.e, rng.integers(4, size=(16, 6)), np.arange(16) % 4, np.arange(16) % 6
        )
        seq = np.arange(16)
        nets, _ = train(
            1, self.e, w.answers(), (seq % 6, w.truth[seq, seq % 6]), steps=3
        )
        rows, _ = run(nets, w, self.e, VARIANTS)
        for key in ("mute", "misbind"):
            np.testing.assert_array_equal(
                rows[key][:, [0, 1, 2, 4, 5, 6]], rows["learn"][:, [0, 1, 2, 4, 5, 6]]
            )
        self.assertEqual(len(rows), len(VARIANTS))
        self.assertGreater(nets["learn"].amend[-1].weight.abs().max().item(), 0)
