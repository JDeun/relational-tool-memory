"""Analytic and reduced synthetic fixtures for polar-frame verification."""

import json
import unittest
from math import cos, pi, sin, sqrt

import numpy as np
import rtm_repair_memodaydory_framecheck as audit


class FrameCheck(unittest.TestCase):
    def test_bisector_intersections_and_ray(self):
        axes = np.tile(np.eye(2), (3, 1, 1))
        base = np.array([[-1.0, -1], [1, 1], [-0.5, 0.25]])
        center, err = audit._project(axes, base, 0)
        self.assertLess(err, 1e-14)
        np.testing.assert_allclose(center, [[1.0005, 1.0005], [0, 0], [0.5005, 0]])
        # The lower-left corner has two active jitter normals at the vertex.
        turn = audit.ANGLE
        corner = 0.0005 / (cos(turn) - sin(turn))
        normal = np.array([cos(turn), -sin(turn)])
        ray = (0.0005 - base[2] @ normal) * normal
        for frame in (axes, axes[:, ::-1]):
            z, err = audit._project(frame, base, turn)
            self.assertLess(err, 1e-14)
            np.testing.assert_allclose(z, [[1 + corner] * 2, [0, 0], ray])

    def test_polar_and_ordered_dynamics(self):
        rows = np.array([[1, -1, 0, 1, 1, 1, 2, 3]])
        axes, final, cap = audit._dynamics(rows)
        raw = np.array([[1, 0], [0.75, sqrt(7) / 4]])
        u, _, vt = np.linalg.svd(raw)
        np.testing.assert_allclose(axes[:, 0], [raw, u @ vt], atol=1e-15)
        for frame, state in zip(axes[:, 0], final[:, 0], strict=True):
            p = np.linalg.solve(frame, [1, -1])
            s = np.column_stack((p * sqrt(2) / (32 * np.linalg.norm(p)), [1, 0]))
            for angle in [7 * pi / 16, 9 * pi / 16]:
                k = np.array([cos(angle), sin(angle)]) / sqrt(1.000001)
                s = 0.98 * (s - 0.5 * np.outer(k, k @ s))
            np.testing.assert_allclose(state, s, atol=1e-15)
        self.assertAlmostEqual(
            cap[0], 0.05 * min(0.98**2, *map(np.linalg.norm, final[:, 0]))
        )

    def test_fallback_and_jitter_order(self):
        # The polar frame can meet the central margin but lacks the extra
        # budget needed to protect the jittered direction. Raw cannot do either.
        rows = np.array([[-1, -1, 0, 1, 2, 2, 0, 0]])
        ref, _ = audit._replay(rows)
        np.testing.assert_array_equal(
            ref["possible"][:, 0], [False, False, True, False]
        )
        np.testing.assert_array_equal(ref["z"][:2], 0)
        np.testing.assert_array_equal(ref["z"][3], ref["z"][2])
        x, y = ref["state"][0, 0, :, 0]
        left = (cos(pi / 32) * x - sin(pi / 32) * y) / sqrt(2.000002)
        right = (cos(pi / 32) * x + sin(pi / 32) * y) / sqrt(2.000002)
        np.testing.assert_allclose(
            ref["scores"][0, 1:, 0, 0], [left, left, right, right]
        )
        np.testing.assert_array_equal(ref["scores"][6, :, 0], [[1, -1]] * 5)

    def test_tamper(self):
        rows = np.array([[-1, 1, 0, 1, 0, 0, 0, 0], [1, -1, 0, 1, 2, 2, 5, 1]])
        ref, _ = audit._replay(rows)
        result = audit._check(ref, rows)
        self.assertTrue(json.loads(json.dumps(result, allow_nan=False))["reproduced"])
        with self.assertRaises(ValueError):
            audit.verify({"rows": rows})
        for key, bad in (
            ("axes", ref["axes"][::-1]),
            ("cap", ref["cap"] + 1e-6),
            ("state", ref["state"].astype(np.float32)),
            ("z", ref["z"] * 1.2),
            ("possible", ~ref["possible"]),
            ("scores", -ref["scores"]),
            ("restored", np.full_like(ref["restored"], np.nan)),
            ("restored", ref["restored"] * 0.99),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit._check({**ref, key: bad}, rows)


if __name__ == "__main__":
    unittest.main()
