"""Tiny hand-specified shared reflections, without a Dory model."""

import unittest

import numpy as np
from rtm_repair_memodaydory_mirrorpath_check import verify


def example(mode="original", dtype=np.float32, gain=1.0):
    state = np.tile(np.array([[1, 3, 0, 0], [-1, 0, 2, 0]], dtype), (4, 1))
    state[2, 3] = -0.0
    enable = np.array([True, False, True, True])
    plan = np.tile(
        np.array([[0.03, 0.06, 0, 0.04], [-0.03, -0.06, 0, -0.04]], dtype), (4, 1)
    )
    plan[2:4] = 0
    plan[4:6, 3] = 0
    plan[6:, :3] = 0
    plan *= gain
    # Probe and the two endpoints span precisely the first three axes.
    reflected = plan.copy()
    reflected[:, 3] *= -1
    parallel = plan.copy()
    parallel[:, 3] = 0
    outside = plan.copy()
    outside[:, :3] = 0
    sent = {
        "original": plan,
        "reflection": reflected,
        "parallel": parallel,
        "outside": outside,
    }[mode]
    post = state + sent
    post[2:4] = state[2:4]
    early = post - state
    rank = np.full(4, 3, np.int64)
    eps = 1e-5
    norm_f = np.array([3.5, -0.2, 1, 1], dtype)
    diff = np.array([0.6, 0.9, 0, 0], dtype)
    inputs = np.stack([state, state + plan, state + reflected, post])
    rms = np.sqrt(np.mean(inputs**2, axis=-1, keepdims=True) + eps)
    local = (inputs / rms * norm_f) @ diff
    return [
        early,
        state,
        plan,
        reflected,
        post,
        rank,
        norm_f * diff,
        local,
        enable,
        mode,
        eps,
    ]


class MirrorPathCheck(unittest.TestCase):
    def test_all_paths_and_rounding(self):
        for dtype in (np.float32, np.float64):
            for mode in ("original", "reflection", "parallel", "outside"):
                with self.subTest(dtype=dtype, mode=mode):
                    data = example(mode, dtype)
                    self.assertIs(verify(*data), True)
                    if mode == "original":
                        self.assertFalse(np.array_equal(data[0], data[2]))

    def test_exact_arithmetic_and_disabled_rows(self):
        for dtype in (np.float32, np.float64):
            for index in (0, 4):
                data = example("reflection", dtype)
                data[index][0, 0] = np.nextafter(data[index][0, 0], dtype(np.inf))
                with self.assertRaisesRegex(ValueError, "bits"):
                    verify(*data)
                data = example("parallel", dtype)
                data[index][2, 3] *= -1
                with self.assertRaisesRegex(ValueError, "bits"):
                    verify(*data)
        data = example()
        data[8][0] = False
        with self.assertRaisesRegex(ValueError, "disabled"):
            verify(*data)
        data = example()
        data[9] = "reflection"
        with self.assertRaisesRegex(ValueError, "post"):
            verify(*data)

    def test_cap_and_nonreflection(self):
        # A small transmitted component cannot compensate for an oversized
        # original plan. In particular some rows transmit nothing at all.
        with self.assertRaisesRegex(ValueError, "cap"):
            verify(*example("outside", gain=2.0))
        data = example()
        data[3] = data[2].copy()
        with self.assertRaisesRegex(ValueError, "reflection"):
            verify(*data)
        data = example()
        data[5][0] -= 1
        with self.assertRaisesRegex(ValueError, "rank"):
            verify(*data)

    def test_local_and_shared_probe(self):
        for i in range(4):
            data = example("outside")
            data[7][i, 1] += 0.01
            with self.subTest(index=i), self.assertRaisesRegex(ValueError, "probe"):
                verify(*data)
        data = example("parallel")
        data[7][1:3] += 0.1
        with self.assertRaisesRegex(ValueError, "probe"):
            verify(*data)
        data = example()
        data[6] *= 2
        with self.assertRaisesRegex(ValueError, "probe"):
            verify(*data)

    def test_malformed(self):
        for i, value in enumerate(example()[:9]):
            for bad in (None, value[:-1], value.astype(np.float64)):
                data = example()
                data[i] = bad
                with self.subTest(i=i), self.assertRaises(ValueError):
                    verify(*data)
            if value.dtype == np.float32:
                data = example()
                data[i].flat[-1] = np.inf
                with self.assertRaises(ValueError):
                    verify(*data)
        for bad in (None, True, 0, -1, np.nan, np.inf, "1e-5", [1e-5]):
            data = example()
            data[-1] = bad
            with self.assertRaises(ValueError):
                verify(*data)
        data = example()
        data[9] = "wrong"
        with self.assertRaises(ValueError):
            verify(*data)
