import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_shadeduneauk as x


class TestEnvelope(unittest.TestCase):
    def test_reverse(self):
        log = [np.array([0.18, 0.82]), np.array([0.25, 0.75]), np.array([0.6, 0.4])] * 7
        signs = [1, 0, 1] * 7
        for n in (5, 7, 10, 21):
            values = []
            allowed = [0] if n - 3 < 6 else ([1, 2] if n - 3 >= 18 else [0, 1, 2])
            for t, l, o, m in np.ndindex(3, 3, 2, 2):
                if t not in allowed:
                    continue
                q = np.zeros((3, 3, 2, 2))
                q[t, l, o, m] = 1
                for i in range(n - 3, n):
                    q = x.u.step(q, log[i], signs[: i + 1])
                values.append(x.u.mode(q)[1])
            np.testing.assert_allclose(
                [min(values), max(values)],
                x.backward(log[:n], signs[:n]),
                atol=1e-12,
                rtol=0,
            )

    def test_replay(self):
        seed = 256566001
        counts = x.m.train(seed, x.z.Clock)
        stream = x.u.sample(seed, 4, 4, counts)
        with patch.object(x.u, "step", wraps=x.u.step) as spy:
            result = x.route(stream, (0.01, 0.08))
            self.assertEqual(spy.call_count, sum(row[2] for row in result))
        self.assertTrue(all(not s.done for _, s, *_ in stream))
        self.assertEqual(
            x.validate(seed, 3, counts, (0.02, 0.1))["diag"]["revision"], 3
        )
