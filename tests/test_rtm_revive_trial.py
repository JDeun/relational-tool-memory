import unittest

import numpy as np
import rtm_revive_cell as cell
import rtm_revive_direct as direct
import rtm_revive_stream as stream
import rtm_revive_trial as trial


class Prospective(unittest.TestCase):
    def test_exhaustive_audit(self):
        rng = np.random.default_rng(509109904)
        h = rng.integers(16, size=(40, 4, 4))
        p = rng.dirichlet(np.ones(8), len(h))
        for j in range(17):
            _, check = trial.checked(h[j:], p[j:])
            self.assertLess(check["error"], 1e-12)
            self.assertEqual(check["actions"] + check["decoders"], 0)

    def test_restore(self):
        rng = np.random.default_rng(509109905)
        h = rng.integers(16, size=(56, 4, 4))
        changed, same = trial.reversibility(cell.init(509109906), h)
        self.assertFalse(trial.compare(changed, same))

    def test_no_current_answer(self):
        rng = np.random.default_rng(509109907)
        array = rng.integers(16, size=(2, 10, 4))
        left, x = stream.seen(array)
        array[0, 6:] ^= 15
        right, y = stream.seen(array)
        self.assertFalse(np.array_equal(x[2], y[2]))
        for mode in (True, False):
            a = stream.retained(left, x, 2, 6, mode)
            b = stream.retained(right, y, 2, 6, mode)
            np.testing.assert_array_equal(a[:3], b[:3])
            np.testing.assert_array_equal(a[6:], b[6:])
        state = direct.fit(left, x)
        for k, v in direct.infer(state, left).items():
            np.testing.assert_allclose(
                v[:3], direct.infer(state, right)[k][:3], atol=1e-14
            )

    def test_hidden_endpoints(self):
        h = np.arange(16).reshape((1, 4, 4))
        policy = trial.plan(h, trial.mix(np.full((1, 8), 0.125)))
        _, a, _, _ = policy
        v = np.zeros((1, 4), int)
        before = trial.observe(v, a)
        v[0, (a[0] + 1) % 4] = 15
        np.testing.assert_array_equal(before, trial.observe(v, a))
