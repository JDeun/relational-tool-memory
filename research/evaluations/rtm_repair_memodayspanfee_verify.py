"""R9219. Rebuild response sensitivity, timer order and amortization inequalities."""

import numpy as np
import rtm_repair_memodayspanfee_measure as m

eq = np.testing.assert_array_equal


def verify(policy, public, sql, grades, raw, score):
    rng = np.random.default_rng(921701)
    for group in range(4):
        base = rng.permutation(6)
        for i in range(6):
            eq(raw["sequence"][6 * group + i], base[(np.arange(6) - i) % 6])
    eq(
        raw["sizes"],
        [
            3 * 256 * 1024 * 4,
            2 * 256 * 1024 * 4,
            2 * 64 * (2 * 8 + 4 * 8 + 4),
            2 * (1024 * 3 + 1) * 8,
            2 * (1024 * 3 + 1) * 8,
            256 * 8,
        ],
    )
    valid = True
    for i, arm in enumerate([0, 4]):
        truth = policy["scores"][0, arm] > 0
        eq(policy["pred"][0, arm], truth)
        expected = (
            np.count_nonzero(truth[0].reshape(32, 8) != truth[1].reshape(32, 8), axis=1)
            * 2
        )
        eq(public["limit"][i], expected)
        for mode, key in enumerate(("singles", "joint")):
            valid = (
                valid
                and np.array_equal(raw[key][i], truth)
                and np.array_equal(raw["bounds"][i, mode], expected)
            )
    shape = (24, 2, 3)
    for key in ("wall", "cpu", "mismatches"):
        if (
            raw[key].shape != shape
            or raw[key].dtype.kind not in "iu"
            or np.any(raw[key] < (0 if key == "mismatches" else 1))
        ):
            raise ValueError("Invalid timing or mismatch counts")
    valid = valid and not raw["mismatches"].any()
    eq(score["steady"], valid)
    clocks = np.sort(np.stack((raw["wall"], raw["cpu"]), axis=-1), axis=0).astype(float)
    mid = (clocks[11] + clocks[12]) / 2000
    p95 = (0.15 * clocks[21] + 0.85 * clocks[22]) / 1000
    build = np.sort(sql["build"], axis=0)[31:33].mean(0) / 1000
    wall = sql["wall"][:, :3].mean(axis=(0, 1, 2)) / 1000
    np.testing.assert_allclose(wall, grades["primary"][:, 2], rtol=0, atol=1e-9)
    for key, values in (("median", mid), ("p95", p95), ("build", build)):
        np.testing.assert_allclose(score[key], values, rtol=1e-12, atol=1e-9)
    n = score["count"]
    if n.shape != (2, 2) or n.dtype.kind != "i":
        raise ValueError("Invalid scenario counts")
    for i, j in np.ndindex(2, 2):
        charge = mid[i, 1, 0] + max(0, build[i + 3] - build[j + 1])
        savings = wall[j + 1] - wall[i + 3]
        np.testing.assert_allclose(
            [score["price"][i, j], score["saved"][i, j]],
            [charge, savings],
            atol=1e-9,
            rtol=0,
        )
        if savings <= 0:
            eq(n[i, j], -1)
        elif n[i, j] < 1 or not (n[i, j] - 1) * savings < charge <= n[i, j] * savings:
            raise ValueError("Inexact amortization threshold")
    passed = grades["passed"] & valid & (n[:, 0] >= 1) & (n[:, 0] <= 192)
    eq(score["passed"], passed)
    return {
        "reproduced": np.asarray(True),
        "steady": np.asarray(valid),
        "passed": passed,
        "count": n,
    }


def report():
    return {
        "run": 9219,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9210, 9213, 9214, 9215, 9217, 9218)],
        "layout": "Checked both source outcomes, action limits, resident state, clock quantiles, execution order and minimal whole scenario counts.",
    }, verify(
        m.span.read(9210),
        m.cap.read(9213),
        m.cap.read(9214),
        m.cap.read(9215),
        m.read(9217),
        m.read(9218),
    )


if __name__ == "__main__":
    m.io.save(m.file(9219, "verify"), *report())
