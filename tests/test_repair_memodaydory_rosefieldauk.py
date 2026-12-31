import unittest

import numpy as np
import rtm_repair_memodaydory_rosefieldauk as r


class Exchange(unittest.TestCase):
    def test_no_self(self):
        for k in range(8):
            p = r.permutation(286366001, k, 8)
            self.assertEqual(sorted(p), list(range(8)))
            self.assertFalse(np.any(p == np.arange(8)))

    def test_replay(self):
        seed = 286366001
        w, _ = r.f.develop(seed + 30000, 1)
        models = r.m.fit(seed + 50000, 1)
        frame = r.prepare(seed, 0, 3, models[1])[2]
        m = r.b.reader(seed + 40000, w, 1)
        bank = r.lut.catalog(w)
        r.m.controls(
            frame[0],
            r.m.evidence(frame[0].prior, frame[0].mask, frame[0].row)[1],
            w,
            m,
            bank,
        )
        duplicate = r.prepare(seed, 0, 3, models[1])[2]
        count = r.exchange([frame, duplicate], np.array([1, 0]), models[0])
        self.assertEqual(count.sum(), 0)
        for v in frame:
            np.testing.assert_allclose(
                v.predictions["memory"], v.predictions["exchange"], atol=1e-12
            )
