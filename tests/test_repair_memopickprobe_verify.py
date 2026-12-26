"""R7848. Independent event weights and probe-choice isolation checks."""

import unittest

import numpy as np
import rtm_repair_memopickprobe_verify as v


def _inputs():
    panel = [
        [((7, 7), 7, 7), ((10, 3), 10, 3), ((20, 20), 20, 20), ((12, 4), 12, 4)],
        [((7, 7), 7, 7), ((20, 20), 20, 20), ((10, 3), 10, 3), ((12, 4), 12, 4)],
        [
            ((3, 2), 900, 901),
            ((4, 1), 903, 906),
            ((5, 2), 906, 909),
            ((8, 1), 904, 908),
        ],
        [
            ((3, 4), 903, 904),
            ((9, 9), 902, 913),
            ((5, 4), 907, 908),
            ((7, 3), 901, 919),
        ],
    ]
    runs = np.asarray([[list(map(repr, row)) for row in case] for case in panel] * 16)
    pref = np.array(
        [
            [1, 0, -1, 1, -1, -1],
            [-1, 0, 1, 1, -1, 1],
            [0, 0, 0, 1, -1, 0],
            [0, 0, 0, 1, -1, 1],
        ]
    )
    priority = np.tile(pref[:, None], (16, 2, 1))
    vote = np.random.default_rng(7848).integers(
        -1, 2, (2, 64, 2, 2, 2, 11), dtype=np.int8
    )
    vote[:, ::4, :, :, :, 0] = 1
    return (
        {"runs": runs, "choice": priority[..., 0].copy()},
        {"vote": vote},
        {"priority": priority},
    )


def _oracle(d, z, x):
    out = np.zeros((2, 64, 2, 11, 6))
    info = np.zeros((64, 6))
    for probe, h in np.ndindex(2, 2):
        useful = d["runs"][:, 1 + probe, 1] != d["runs"][:, 1 + probe, 2]
        chance = (1 + (1 - 2 * probe) * x["priority"][:, h]) / 2
        info += 0.5 * useful[:, None] * chance
    for env, (drift, reliability) in enumerate(((0.0, 1.0), (0.25, 0.9))):
        for truth, old_error, probe_error, probe in np.ndindex(2, 2, 2, 2):
            h, b = truth ^ old_error, truth ^ probe_error
            chance = (1 + (1 - 2 * probe) * x["priority"][:, h]) / 2
            mass = 0.5 * (drift if old_error else 1 - drift)
            mass *= 1 - reliability if probe_error else reliability
            v = z["vote"][:, :, probe, h, b]
            points = (v == (1 - 2 * truth)) + 0.5 * (v == 0)
            out[:, :, env] += mass * points[..., None] * chance[:, None, :]
    groups = out.reshape(2, 16, 2, 2, 2, 11, 6).mean(3)
    return {
        "groups": groups,
        "informative": info.reshape(16, 2, 2, 6).mean(2),
        "summary": groups.mean((1, 3)),
        "overall": groups.mean((1, 2)),
    }


class TestProbeChoice(unittest.TestCase):
    def test_explicit_events(self):
        d, z, x = _inputs()
        y = _oracle(d, z, x)
        result = v.verify(d, z, x, y)
        np.testing.assert_array_equal(
            result["informative"][:, 0], np.tile([1, 0.5, 0, 0.5, 0.5, 0], (16, 1))
        )
        np.testing.assert_array_equal(result["informative"][:, 1], 1)
        groups = result["groups"]
        np.testing.assert_allclose(
            groups[..., 0] + groups[..., 2], 2 * groups[..., 1], atol=1e-14, rtol=0
        )

    def test_removing_replies_and_permuting_inputs(self):
        d, _, x = _inputs()
        rows = d["runs"].copy()
        rows[:, 1:3, 1:] = "?"
        np.testing.assert_array_equal(v._priority(rows), x["priority"])
        for h in range(2):
            masked = rows.copy()
            masked[:, 0, 2 - h] = "?"
            for i, row in enumerate(masked):
                got = v._choose(row[:, 0], row[0, 1 + h], row[3, 1:].astype(int))
                np.testing.assert_array_equal(got, x["priority"][i, h])
        swapped = v._priority(rows[:, [0, 2, 1, 3]])
        np.testing.assert_array_equal(
            swapped[..., [0, 2, 5]], -x["priority"][..., [0, 2, 5]]
        )

    def test_history_selects_probe_before_observing_errors(self):
        _, z, x = _inputs()
        priority = x["priority"].copy()
        priority[:, 0, 0] = 1
        priority[:, 1, 0] = -1
        votes = z["vote"]
        votes[:] = 0
        votes[:, :, 0, :, :, 0] = 1
        votes[:, :, 1, :, :, 0] = -1
        groups = v.recount(votes, priority)
        np.testing.assert_array_equal(groups[:, :, :, 0, 0, 0], 1)
        np.testing.assert_array_equal(groups[:, :, :, 1, 0, 0], 0.75)
        np.testing.assert_array_equal(groups[..., 1:, :], 0.5)

    def test_corruption(self):
        d, z, x = _inputs()
        y = _oracle(d, z, x)
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, dict(y, overall=y["overall"] + 0.01))
        d["choice"][0, 0] *= -1
        with self.assertRaises(AssertionError):
            v.verify(d, z, x, y)
