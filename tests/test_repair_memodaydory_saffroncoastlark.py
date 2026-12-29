import unittest

import numpy as np
import rtm_repair_memodaydory_saffroncoastlark as m


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0.7, 1.8, 560).reshape(16, 35)
        self.parts = np.eye(35)[[22, 12, 3, 27]]
        self.w = np.array([0.25, 0.35, 0.18, 0.22])

    def test_formula(self):
        self.assertEqual(len(set(m.ARMS)), 52)
        p = self.parts
        for v in (p, (*p[:3], p[2]), (*p[:3], p[2].copy())):
            for w in (self.w, np.array([1.0, 0.0, 0.0, 0.0])):
                for rule in ([0, 1, 2, 1], [2, 1, 0, 2], [2] * 4, [0] * 4, [1] * 4):
                    c = np.empty(16)
                    a, r, k = m.decide(m.data(v, w, self.x), rule, c)
                    b, s, j = m.literal(v, w, self.x, rule)
                    np.testing.assert_allclose(a, b, atol=1.0e-12, rtol=0.0)
                    np.testing.assert_array_equal(c, 0.5 * j)
                    np.testing.assert_array_equal(r, s)
                    np.testing.assert_array_equal(k, j)
                    np.testing.assert_allclose(a.sum(1), 1.0)

    def test_exclusion(self):
        rule = [0, 1, 1, 2]

        def read(x):
            return m.decide(m.data(self.parts, self.w, x), rule)

        a = read(self.x)
        for i in range(len(self.x)):
            x = self.x.copy()
            x[i] = self.x[i, ::-1]
            for u, v in zip(a, read(x), strict=True):
                np.testing.assert_allclose(u[i], v[i], atol=1.0e-13, rtol=0.0)

    def test_exhaustive(self):
        rng = np.random.default_rng(149146001)
        for _ in range(8):
            a = rng.integers(0, 8, (24, 4, 3, 3))
            left = np.stack([np.delete(a, i, 0).sum(0) for i in range(24)])
            scores = (left - left[:, :, :, 1:2]).min(axis=(0, 2))
            expected = [int(v.argmax()) if max(v) > 0 else 1 for v in scores]
            self.assertEqual(expected, m.consensus(a))

    def test_single_policy_reversal(self):
        a = np.zeros((24, 4, 3, 3), int)
        a[:3, 0, :, 2] = 1
        a[:3, 1, :2, 2] = 2
        a[0, 2, :, 2] = 7
        a[:2, 3, :, 0] = a[:2, 3, :, 2] = 3
        self.assertEqual(m.consensus(a), [2, 1, 1, 0])
        a[3, 0, 2, 1] = 2
        self.assertEqual(m.consensus(a), [1, 1, 1, 0])

    def test_acquisition(self):
        counts = np.zeros((24, 4, 3, 3), int)
        counts[0:2, 0, 0, 1] = 3
        counts[0:3, 1, 2, :] = 2
        counts[0, 2, 2, 1] = 7
        counts[0:3, 3, 1, 2] = 4
        p = m.acquisition(
            {
                "answer": [2, 0, 1, 0],
                "robust": [1, 2, 1, 1],
                "cross": [1] * 4,
                "switch": {
                    "cross": counts,
                    "peer_square": counts[:, :, :, 1],
                    "geo_square": counts[:, :, :, 1],
                    "center_square": counts[:, :, :, 1],
                    "former_square": counts[:, :, :, 1],
                    "flat_square": counts[:, :, :, 1],
                    "limited_hits": counts[:, :, :, 1],
                    "limited_square": counts[:, :, :, 1],
                    "source_hits": counts[:, :, :, 1],
                    "source_square": counts[:, :, :, 1],
                    "power_hits": counts[:, :, :, 1],
                    "square": counts[:, :, :, 1],
                },
            }
        )
        self.assertEqual(p["acquire"], [0, 2, 1, 1])
        self.assertEqual(p["all_readers"], [1, 2, 1, 1])
        for k in ("memory", "external", "full", "table", "output"):
            self.assertEqual(m.policies(p, k), (p["cv_request"], p["cv_read"]))
        self.assertEqual(m.policies(p, "learn_action"), (p["answer"], [1] * 4))
        self.assertEqual(m.policies(p, "paired_heads"), (p["acquire"], p["answer"]))

    def test_loo_pairs(self):
        a = np.zeros((24, 4, 3, 3), dtype=np.int64)
        a[0, 0, 2, 0] = 8
        a[:2, 1, 0, 2] = a[:2, 1, 2, 2] = 3
        a[:2, 2, 1, 0] = a[:2, 2, 0, 2] = 3
        a[:3, 3, 2, 0] = 1
        selected, score = m.choose_pair(a)
        self.assertEqual(selected.tolist(), [[1, 1], [2, 2], [0, 2], [2, 0]])
        expected = np.stack([np.delete(a, i, 0).sum(0) for i in range(len(a))])
        np.testing.assert_array_equal(
            score, (expected - expected[:, :, 1:2, 1:2]).min(0)
        )
        self.assertEqual(
            m.choose_pair(a, True)[0].tolist(), [[1, 1], [2, 2], [1, 1], [1, 1]]
        )

    def test_fold_purity_and_margin(self):
        a = np.zeros((24, 4, 3, 3), dtype=int)
        a[:, 0, 2, 1] = 1
        a[:4, 1, 2, 1] = 8
        a[:, 2, 0, 2] = 1
        a[:, 2, 2, 2] = 1
        a[:8, 3, 0, 1] = 2
        safer, scores, margin = m.heldout_pair(a)
        self.assertEqual(safer.tolist(), [[2, 1], [1, 1], [2, 2], [0, 1]])
        self.assertEqual(margin.tolist(), [20, 0, 0, 8])
        self.assertTrue((scores[:, 1] == 0).all())
        for j in range(6):
            keep = np.arange(24) // 4 != j
            x = a[keep]
            y = a.copy()
            y[~keep] += np.arange(9).reshape(1, 1, 3, 3) * 100
            for diagonal in (True, False):
                z, floor = m.choose_pair(x, diagonal)
                other, _ = m.choose_pair(y[keep], diagonal)
                np.testing.assert_array_equal(z, other)
                mat = np.stack([np.delete(x, i, 0).sum(0) for i in range(20)])
                np.testing.assert_array_equal((mat - mat[:, :, 1:2, 1:2]).min(0), floor)

    def test_temper(self):
        parts = self.parts
        w = self.w
        x = self.x.copy()
        x[0, :3] = 0.0
        vals = m.data(parts, w, x)
        for choice in [[2] * 4, [1] * 4, [0] * 4, [2, 1, 0, 1]]:
            channel = np.zeros(16)
            p, r, lev = m.tempered(vals, choice, channel)
            q, s, ref = m.explicit_power(parts, w, x, choice)
            np.testing.assert_allclose(p, q, atol=2.0e-13, rtol=0.0)
            np.testing.assert_array_equal(r, s)
            np.testing.assert_array_equal(lev, ref)
            np.testing.assert_array_equal(channel, 0.5 * lev)
        np.testing.assert_array_equal(
            m.tempered(vals, [2] * 4)[0], m.decide(vals, [1] * 4)[0]
        )
        np.testing.assert_allclose(
            m.tempered(vals, [0] * 4)[0],
            np.broadcast_to(0.5 * vals[1] + 0.5 / 35, (16, 35)),
            atol=1.0e-14,
            rtol=0.0,
        )

    def test_power_floor(self):
        x = np.zeros((24, 4, 3), dtype=int)
        x[0, 0, 0] = 5
        x[:3, 1, 0:2] = 2
        x[:3, 2, 0] = 4
        x[:3, 3, 2] = 5
        self.assertEqual(m.learn_power(x)[0], [2, 1, 0, 2])

    def test_brier(self):
        loss = np.full((24, 4, 3), 4.0)
        loss[0, 0, 0] = 0.0
        loss[:2, 1, :2] = 0.0
        loss[:3, 2, 0] = 0.0
        loss[:5, 3, 2] = 0.0
        action, floor = m.learn_brier(loss)
        self.assertEqual(action, [2, 1, 0, 2])
        expected = np.stack([np.delete(loss, i, 0).sum(0) / 4 for i in range(24)])
        np.testing.assert_array_equal(floor, (expected[:, :, 2:3] - expected).min(0))

    def test_omission(self):
        x = np.arange(56, dtype=float).reshape(8, 7) % 9
        for q in (x, x + 1.0, np.zeros_like(x), x[:2]):
            a, b = m.one_absent(q)
            np.testing.assert_allclose(
                b, m.literal_absent(q), rtol=1.0e-13, atol=1.0e-14
            )
            np.testing.assert_allclose(
                a, np.stack([np.delete(q, j, 0).prod(0) for j in range(len(q))])
            )
            for j in range(len(q)):
                row = q.copy()
                row[j] += 1
                aa, bb = m.one_absent(row)
                np.testing.assert_array_equal(aa[j], a[j])
                np.testing.assert_array_equal(bb[j], b[j])
        a, b = m.one_absent(x)
        scale = np.arange(1, 9, dtype=float)
        u, v = m.one_absent(x * scale[:, None])
        for r, s in ((a, u), (b, v)):
            np.testing.assert_allclose(s, r * (scale.prod() / scale)[:, None])
        # For two sources, exclusion and replacement leave just a row mean.
        a, b = m.one_absent(x[:2])
        np.testing.assert_allclose(
            b, np.broadcast_to(x[:2][::-1].mean(1, keepdims=True), b.shape)
        )

    def test_loss_direction(self):
        loss = np.full((24, 4, 3), 2.0)
        loss[:2, 0, 1:] = 1
        loss[0, 1, 1:] = 0
        loss[:, 2, 2] = 0.5
        policy, _ = m.select_absent(-loss / 4.0)
        self.assertEqual(policy, [1, 0, 2, 0])

    def test_order(self):
        x = np.array([[9.0, 1.0], [1.0, 3.0], [1.0, 3.0]])
        a, b = m.one_absent(x)
        np.testing.assert_array_equal(a[0], [1.0, 9.0])
        np.testing.assert_array_equal(b[0], [2.0, 6.0])
        y = m.mixed_source((a, np.array([0.5, 0.5]), np.zeros(3, int)), x, [1] * 4)[0]
        np.testing.assert_allclose(y[0], [1 / 6, 5 / 6])
        self.assertLess(y[0, 0], 0.17)
        self.assertGreater(0.5 * (1 / 10 + 2 / 8), 0.17)

    def test_direct_source(self):
        x = self.x.copy()
        x[:2, :3] = 0.0
        values = m.data(self.parts, self.w, x)
        for r in ([0] * 4, [0, 1, 2, 1], [2] * 4, [1] * 4):
            ch = np.empty(16)
            test = m.mixed_source(values, x, r, ch)
            ref = m.literal_source(self.parts, self.w, x, r)
            for a, b in zip(test, ref, strict=True):
                np.testing.assert_allclose(a, b, atol=1.0e-13, rtol=0.0)
            np.testing.assert_array_equal(ch, 0.5 * ref[2])
        np.testing.assert_array_equal(
            m.mixed_source(values, x, [0] * 4)[0], m.tempered(values, [2] * 4)[0]
        )

    def test_independent_direct(self):
        x = self.x.copy()
        x[0, :5] = 0
        vals = m.data(self.parts, self.w, x)
        for r in ([0] * 4, [1] * 4, [2] * 4, [1, 2, 0, 1]):
            c = np.empty(len(x))
            x0 = m.independent_source(vals, x, r, c)
            x1 = m.explicit_independent(self.parts, self.w, x, r)
            for f, h in zip(x0, x1, strict=True):
                np.testing.assert_allclose(f, h, atol=1.0e-12, rtol=0.0)
            np.testing.assert_array_equal(c, 0.5 * x1[2])
            self.assertTrue(np.isfinite(x0[0]).all())
        np.testing.assert_array_equal(
            m.independent_source(vals, x, [0] * 4)[0],
            m.mixed_source(vals, x, [0] * 4)[0],
        )

    def test_two_replacements(self):
        x = np.array([[9.0, 1.0], [1.0, 3.0], [1.0, 3.0]])
        a, b = m.one_absent(x)
        for k in range(3):
            u = k / 4.0
            truth = (1 - u) ** 2 * a[0] + 2 * u * (1 - u) * b[0] + 4 * u * u
            ref = m.independent_source(
                (a, np.array([0.5, 0.5]), np.zeros(3, int)), x, [k] * 4
            )[0][0]
            np.testing.assert_allclose(ref, truth / truth.sum())
        self.assertFalse(np.allclose(ref, b[0] / b[0].sum()))

    def test_sources(self):
        x = self.x.copy()
        x[0, :3] = 0.0
        v = m.data(self.parts, self.w, x)
        for rule in ([0] * 4, [1] * 4, [2] * 4, [2, 1, 0, 1]):
            ch = np.empty(16)
            actual = m.dissonance(v, x, rule, ch)
            expected = m.direct_disagreement(self.parts, self.w, x, rule)
            for f, h in zip(actual, expected, strict=True):
                np.testing.assert_allclose(f, h, rtol=0.0, atol=1.0e-12)
            np.testing.assert_array_equal(ch, 0.5 * expected[2])
            for policy in ("target", "reverse", "roll", "flat"):

                def read(q, rule=rule, policy=policy):
                    return m.dissonance(
                        m.data(self.parts, self.w, q), q, rule, policy=policy
                    )[0]

                y = x.copy()
                y[3] = y[3, ::-1]
                np.testing.assert_allclose(
                    read(x)[3], read(y)[3], rtol=0.0, atol=1.0e-12
                )
                np.testing.assert_allclose(
                    read(x), read(x * np.arange(1, 17)[:, None]), atol=1.0e-12, rtol=0.0
                )
                if policy != "roll":
                    np.testing.assert_allclose(
                        read(x), read(x[::-1])[::-1], rtol=0.0, atol=1.0e-12
                    )
            u = m.data(self.parts, np.array([1.0, 0.0, 0.0, 0.0]), x)
            for key in ("flat", "roll", "reverse"):
                np.testing.assert_allclose(
                    m.dissonance(u, x, rule)[0],
                    m.dissonance(u, x, rule, policy=key)[0],
                    atol=1.0e-12,
                )
        x[2] = 0
        with self.assertRaises(ValueError):
            m.dissonance(v, x, [1] * 4)

    def test_mass(self):
        x = np.linspace(0.5, 1.7, 560).reshape(16, 35)
        x[0, ::3] = 0.0
        x[6] = x[6, ::-1]
        values = m.data(self.parts, self.w, x)
        p = values[1]
        prob = x.mean(1) / (x.mean(1) + x @ p)
        for k in range(3):
            result = m.dissonance(values, x, [k] * 4)[0]
            np.testing.assert_allclose(
                result,
                m.dissonance(values, x, [k] * 4, all_rows=True)[0],
                rtol=0.0,
                atol=1.0e-14 if k == 0 else 0.0,
            )
            for i in range(16):
                z = np.delete(x, i, 0)
                rate = np.delete(prob, i)
                u = k / 4.0 * (1.0 - rate.mean() + rate)
                self.assertAlmostEqual(u.sum(), 15 * k / 4.0)
                self.assertGreaterEqual(u.min(), k / 60.0)
                self.assertLessEqual(u.max(), 29 * k / 60.0)
                for policy, v in (
                    ("target", u),
                    ("roll", np.roll(u, 1)),
                    ("reverse", k * 0.5 - u),
                    ("flat", np.full(15, k / 4.0)),
                ):
                    if policy != "flat":
                        self.assertAlmostEqual(v.std(), u.std())
                    q = (p + 1.0 / 35) * (
                        (1.0 - v[:, None]) * z + v[:, None] * z.mean(1, keepdims=True)
                    ).prod(0)
                    np.testing.assert_allclose(
                        m.dissonance(values, x, [k] * 4, policy=policy)[0][i],
                        q / q.sum(),
                        atol=1.0e-12,
                        rtol=0.0,
                    )

    def test_wrong_history(self):
        x = np.ones((16, 2))
        x[1:3] = [[0.1, 1.9], [0.8, 1.2]]
        a = m.one_absent(x)[0]
        values = a, np.array([1.0, 0.0]), np.zeros(16, int)
        for key in ("target", "flat"):
            y = m.dissonance(values, x, [2] * 4, policy=key)[0][0]
            if key == "target":
                self.assertGreater(y[0], y[1])
            else:
                self.assertAlmostEqual(y[0] / y[1], 27 / 29)

    def test_former(self):
        x = self.x.copy()
        x[0, :3] = 0.0
        v = m.data(self.parts, self.w, x)
        np.testing.assert_array_equal(
            m.original_source(v, x, [0] * 4)[0], m.dissonance(v, x, [0] * 4)[0]
        )
        for i in range(16):
            z = np.delete(x, i, axis=0)
            r = 1.0 / (1.0 + (z @ v[1]) / z.mean(1))
            w = (1.0 / 35 + v[1]) * (
                (1 - r[:, None]) * z + r[:, None] * z.mean(1, keepdims=True)
            ).prod(0)
            np.testing.assert_allclose(
                m.original_source(v, x, [2] * 4)[0][i],
                w / w.sum(),
                atol=1.0e-12,
                rtol=0.0,
            )

    def test_geometric(self):
        x = self.x.copy()
        x[3:5, 3:5] = 0.0
        rng = np.random.default_rng(149147001)
        for y in (x, rng.uniform(0.01, 2.0, x.shape)):
            v = m.data(self.parts, self.w, y)
            for rule in ([0] * 4, [1] * 4, [2] * 4, [0, 2, 1, 2]):
                channel = np.zeros(16)
                got = m.symmetric(v, y, rule, channel)
                literal = m.literal_pool(self.parts, self.w, y, rule)
                for u, z in zip(got, literal, strict=True):
                    np.testing.assert_allclose(u, z, atol=1.0e-12, rtol=0.0)
                np.testing.assert_array_equal(channel, 0.5 * got[2])
                for method in ("stable", "products", "swap"):
                    np.testing.assert_allclose(
                        m.symmetric(v, y, rule, method=method)[0],
                        got[0],
                        atol=1.0e-12,
                        rtol=0.0,
                    )
                pair = [
                    m.dissonance(v, y, rule, policy=k)[0] for k in ("target", "reverse")
                ]
                g = np.sqrt(pair[0] * pair[1])
                np.testing.assert_allclose(
                    g / g.sum(1, keepdims=True), got[0], atol=1.0e-12, rtol=0.0
                )

    def test_balance(self):
        x = self.x.copy()
        x[0, 2] = 0.0

        def read(y):
            return m.symmetric(m.data(self.parts, self.w, y), y, [1, 2, 0, 2])[0]

        truth = read(x)
        for i in range(16):
            y = x.copy()
            y[i] = x[i, ::-1]
            np.testing.assert_allclose(read(y)[i], truth[i], atol=1.0e-12, rtol=0.0)
        np.testing.assert_allclose(read(x[::-1])[::-1], truth, atol=1.0e-12, rtol=0.0)
        np.testing.assert_allclose(
            read(x * np.arange(1, 17)[:, None]), truth, atol=1.0e-12, rtol=0.0
        )
        v = m.data(self.parts, np.array([1.0, 0.0, 0.0, 0.0]), x)
        np.testing.assert_allclose(
            m.symmetric(v, x, [2] * 4)[0],
            m.dissonance(v, x, [2] * 4, policy="flat")[0],
            atol=1.0e-12,
            rtol=0.0,
        )
        x[0] = 0.0
        with self.assertRaises(ValueError):
            m.symmetric(v, x, [1] * 4)

    def test_row_scaling(self):
        v = m.data(self.parts, self.w, self.x)
        y = m.symmetric(v, self.x, [2] * 4)[0]
        for s in (1.0e-175, 1.0e175):
            for name in ("products", "factors", "stable"):
                a = m.symmetric(v, s * self.x, [2] * 4, method=name)[0]
                np.testing.assert_allclose(a, y, atol=1.0e-12, rtol=0.0)

    def test_sign_information(self):
        x = np.ones((16, 2))
        for rows, expected in (
            ([[0.1, 1.9], [0.8, 1.2]], 0.8915189670620529),
            ([[0.4, 1.6], [0.4, 1.6]], 715737 / 826579),
        ):
            x[1:3] = rows
            v = m.one_absent(x)[0], np.array([1.0, 0.0]), np.zeros(16, int)
            y = m.symmetric(v, x, [2] * 4)[0][0]
            self.assertAlmostEqual(y[0] / y[1], expected)
            self.assertGreater(m.dissonance(v, x, [2] * 4)[0][0, 0], 0.5)

    def test_peers(self):
        x = np.random.default_rng(149148001).uniform(0.01, 1.9, self.x.shape)
        x[3, :14] = 0.0
        x[6, 0] = 0.0
        vals = m.data(self.parts, self.w, x)
        for r in ([0] * 4, [2] * 4, [1, 2, 0, 1], [1] * 4):
            ch = np.empty(16)
            a, area, k = m.peers(vals, x, r, ch)
            b, area2, l = m.literal_peers(self.parts, self.w, x, r)
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-12)
            np.testing.assert_array_equal(k, l)
            np.testing.assert_array_equal(area, area2)
            np.testing.assert_array_equal(ch, k / 2)
            xp = x.copy()
            xp[2] = 0.5
            np.testing.assert_allclose(
                a[2],
                m.peers(m.data(self.parts, self.w, xp), xp, r)[0][2],
                atol=1.0e-12,
                rtol=0,
            )
            np.testing.assert_allclose(
                a,
                m.peers(vals, x * np.geomspace(1.0e-120, 1.0e120, 16)[:, None], r)[0],
                atol=1.0e-12,
                rtol=0.0,
            )
            xp[2] = 0
            with self.assertRaises(ValueError):
                m.peers(vals, xp, r)

    def test_peer_rates(self):
        y = np.ones((16, 35))
        idx = np.array([0])
        j = np.arange(1, 16)[None, :]
        y[1, 0] = 1.0e-102
        y[2, 0] = 1.0e-180
        y[3, :] = 0
        y[3, 0] = 1.0
        for z in (y, y.copy()):
            z = z / z.mean(1, keepdims=True)
            r = m.peer_rates(z, idx, j)
            for pos in range(15):
                f = np.delete(z[1:], pos, 0).prod(0)
                f = f / f.sum() if f.sum() else np.full(35, 1 / 35)
                self.assertAlmostEqual(r[0, pos], 1.0 / (1.0 + f @ z[pos + 1]))
            y[4, 0] = 0

    def test_peer_mass_and_direction(self):
        for n, e, b, constant, peer in [
            (2, 0.2, 0.4, 242 / 243, 1.011435092),
            (3, 0.3, 0.9, 0.939358633, 1.177985750),
        ]:
            x = np.ones((16, 35))
            x[1 : n + 1, :2] = [1 + e, 1 - e]
            x[n + 1, :2] = [1 - b, 1 + b]
            x[n + 2 :, 2:] = 0
            v = m.data(self.parts, np.array([1.0, 0.0, 0.0, 0.0]), x)
            for name, ratio in [("target", peer), ("flat", constant)]:
                p = m.peers(v, x, [2] * 4, policy=name)[0][0]
                self.assertAlmostEqual(p[0] / p[1], ratio)
                self.assertLess(p[2:].max(), min(p[0], p[1]))
            z = x / x.mean(1, keepdims=True)
            r = m.peer_rates(z, np.array([0]), np.arange(1, 16)[None, :])
            self.assertAlmostEqual(((1 + r - r.mean()) / 2).sum(), 7.5)

    def test_similarity(self):
        x = np.random.default_rng(149149001).uniform(0.0, 2.0, (16, 35))
        x[0] = 1.0
        x[1] = x[2] = x[3]
        x[4, :4] = 0.0
        v = m.data(self.parts, self.w, x)
        for rule in ([0] * 4, [1] * 4, [2] * 4, [0, 1, 2, 1]):
            c = np.empty(16)
            p, r, k = m.similar(v, x, rule, c)
            b, s, l = m.literal_similar(self.parts, self.w, x, rule)
            np.testing.assert_allclose(p, b, atol=1.0e-12, rtol=0)
            np.testing.assert_array_equal(k, l)
            np.testing.assert_array_equal(c, 0.5 * l)
            np.testing.assert_array_equal(r, s)
            np.testing.assert_allclose(
                m.similar(v, x * np.geomspace(1.0e-100, 1.0e100, 16)[:, None], rule)[0],
                p,
                atol=1.0e-12,
                rtol=0,
            )
            x0 = x.copy()
            x0[2] = 1.0
            np.testing.assert_allclose(
                m.similar(m.data(self.parts, self.w, x0), x0, rule)[0][2],
                p[2],
                atol=1.0e-12,
                rtol=0,
            )
            np.testing.assert_allclose(
                m.similar(m.data(self.parts, self.w, x[::-1]), x[::-1], rule)[0][::-1],
                p,
                atol=1.0e-12,
                rtol=0,
            )

    def test_similarity_ties(self):
        for y, value in [(np.ones((16, 2)), 0.0), (np.array([[1.5, 0.5]] * 16), 1.0)]:
            ix = np.arange(16)
            j = np.arange(15)
            j = j + (j >= ix[:, None])
            np.testing.assert_allclose(
                m.similarity_rates(y, ix, j), value, atol=1.0e-12, rtol=0.0
            )
        y[3:] = 1
        r = m.similarity_rates(y, ix, j)
        np.testing.assert_allclose(r[0, :2], 1.0)
        y[2] = 1
        self.assertAlmostEqual(m.similarity_rates(y, ix, j)[0, 0], 0.0)

    def test_repeated_clues(self):
        x = np.ones((16, 2))
        x[1:3] = [1.5, 0.5]

        def odds(func, p):
            v = m.one_absent(x)[0], np.array([p, 1.0 - p]), np.zeros(16, int)
            q = func(v, x, [2] * 4)[0][0]
            return q[0] / q[1]

        def flat(v, x, rule):
            return m.similar(v, x, rule, policy="flat")

        self.assertAlmostEqual(odds(flat, 1 / 54), 35 / 36)
        self.assertAlmostEqual(odds(m.peers, 1 / 54), 0.35 * (1363 / 797) ** 2)
        self.assertAlmostEqual(odds(flat, 1 / 6), 25 / 18)
        self.assertAlmostEqual(odds(m.similar, 1 / 6), 0.5 * (31 / 29) ** 2)
