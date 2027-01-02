"""Known router signs, ties, false recoveries and downstream losses."""

import unittest

import numpy as np
from rtm_repair_memotopicroute_verify import verify


def fixture():
    group, task, order, query = np.indices((64, 2, 2, 2)).reshape(4, -1)
    match = order ^ query
    old = group % 2
    pref = group // 2 % 2
    limited = group // 4 % 2
    keys = np.column_stack(
        (
            old,
            task | limited,
            task | (1 - limited),
            pref,
            order,
            np.zeros(512, int),
            1 - order,
            np.zeros(512, int),
        )
    )
    target = np.column_stack(
        (pref ^ (limited & (1 - task)), np.where(task, 6 + (old ^ query), 8))
    )
    d = {"keys": keys, "target": target, "match": match}
    scale = np.array([0.25, 0.5, 1, 0.125, 0.25, 0.5], dtype=np.float32)
    sim = np.zeros((2, 512, 2, 6), np.float32)
    sim[:, :256, 0] = scale
    south = slice(256, None)
    sign = 1 - 2 * match[south]
    early = group[south] < 48
    sim[0, south, 0, 0] = sign * scale[0]
    sim[0, south, 0, 1] = sign * scale[1] * np.where(early, 1, -1)
    sim[1, south, 0, 1] = sign * scale[1]
    sim[:, south, 0, 2] = -sign
    margin = np.zeros((2, 256, 3))
    margin[0, :, 1] = sign
    margin[0, :, 2] = sign * np.where(early, 1, -1)
    margin[0, :, 0] = margin[0, :, 2] * float(np.float32(1 / 6))
    margin[1, :, 2] = sign
    action = np.broadcast_to(target[south, None, :], (2, 256, 3, 2)).copy()
    ambiguous = task[south] == 1
    for route in (0, 2):
        bad = ambiguous & ~early
        action[0, bad, route, 1] = 13 - action[0, bad, route, 1]
    action[1, ambiguous, :2, 1] = 6
    retrieved = np.zeros((2, 32, 3), bool)
    retrieved[0, :16] = True
    retrieved[0, :, 1] = True
    retrieved[1, :, 2] = True
    realized = np.zeros((2, 32, 2), bool)
    realized[0, :24, 0] = True
    realized[0, :8, 1] = True
    realized[0, 16:24, 1] = True
    realized[1, :, 0] = True
    realized[1, :8, 1] = True
    pred = np.broadcast_to(target[south, None, :], (2, 256, 8, 2)).copy()
    for m, g, r in np.argwhere(~realized):
        pred[m, 8 * g + 4, r * 2, 1] = 1
    pred[0, 0, 0, 0] ^= 1
    pred[1, :2, 2, 1] = 1
    raw = [
        {
            "scale": scale.copy(),
            "sim": sim[m].copy(),
            "pred": pred[m].copy(),
            "slot_router": np.eye(6, dtype=np.float32)[0],
            "external_router": np.eye(6, dtype=np.float32)[1],
        }
        for m in range(2)
    ]
    y = {"pred": pred, "sim": sim}
    h = {"margin": margin, "action": action, "read": pred[:, :, [0, 2]]}
    z = {
        "retrieved": retrieved,
        "realized": realized,
        "gain": np.array([[0.5, 0], [0, 1]]),
        "retention": np.array([[0.75, 0.5], [-1.0, 0.25]]),
        "clear": np.array([[127, 128], [128, 126]]) / 128,
    }
    return d, raw, y, h, z


class TestRoutingReplay(unittest.TestCase):
    def test_ties_and_conditional_retention(self):
        args = fixture()
        result = verify(*args)
        for key, expected in args[-1].items():
            np.testing.assert_array_equal(result[key], expected)
        self.assertFalse(result["retrieved"][1, :, 1].any())
        self.assertTrue(result["realized"][1, :, 0].all())

    def test_corrupted_intermediate_and_final_results(self):
        for index, field in (
            (3, "margin"),
            (3, "action"),
            (3, "read"),
            (4, "retrieved"),
            (4, "realized"),
            (4, "gain"),
            (4, "retention"),
            (4, "clear"),
        ):
            args = fixture()
            value = args[index][field]
            value.flat[0] = 0 if value.flat[0] else 1
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify(*args)

    def test_weights_and_normalization(self):
        for key in ("slot_router", "external_router", "scale"):
            args = fixture()
            args[1][0][key][0] += 0.25
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify(*args)
        args = fixture()
        args[0]["match"][260] ^= 1
        with self.assertRaises(ValueError):
            verify(*args)


if __name__ == "__main__":
    unittest.main()
