"""Test the peer voter and decision replay together, without running real confirmations."""

import unittest

import numpy as np
from rtm_repair_memoauditwhich_replay import replay
from rtm_repair_memopeerfix_audit import audit
from rtm_repair_memopeerfix_check import check
from rtm_repair_memopeerfix_choose import choose
from rtm_repair_memopeerfix_policy import decide
from rtm_repair_memopeerfix_score import compute
from test_repair_memostaleone_replay import fixture


class Joint(unittest.TestCase):
    def test_two_error_sources(self):
        emb, bits, train, choice = fixture()
        x = choose(emb, bits, train)
        old = replay(emb, bits, train, choice)
        np.testing.assert_array_equal(x["index"], old["index"])

        def repeat(a):
            return np.repeat(a[:, None], 2, 1)

        reverse = decide(repeat(x["permit"]), repeat(old["stored"]))
        audit(emb, bits, train, choice, dict(x, reverse=reverse[:, 0]))
        rng = np.random.default_rng(8271)
        group = rng.permutation(128) % 16
        keep = np.ones((2, 128, 8), bool)
        keep[:, :, 5] = False
        reply = np.tile(train[:, 5], (2, 1))
        current = rng.integers(2, size=(2, 2, 128, 2, 8, 26), dtype=bool)
        current[0, 0, :69, :, :, :] = train[:69, None, :, None]
        args = current, reverse, reply, train, keep, group
        z = compute(*args)
        check(*args, z)
        # Correcting a conflict must map either starting orientation to
        # the same stored sign when the delivered response is held fixed.
        np.testing.assert_array_equal(z["counts"][0, :, :, 1], z["counts"][1, :, :, 1])
        current[:, :, :, :, 5, :] ^= True
        check(*args, z)
