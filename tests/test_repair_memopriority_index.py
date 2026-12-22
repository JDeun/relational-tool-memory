"""R7557. Check all observed histories by scalar indexing of synthetic displays."""

import unittest

import numpy as np
import rtm_repair_memopriority_policy as policy

READERS = (
    "feedback",
    "vector",
    "external",
    "direct",
    "disabled",
    "train mean",
    "previous feedback",
    "cosine",
    "off",
    "full",
)
STATES = (
    "clean",
    "wrong past",
    "check only",
    "restored",
    "wrong check",
    "both wrong",
    "past only",
)


def _sign(value):
    return 0 if abs(value) <= 1e-12 else 1 if value > 0 else -1


def _gap(logits, row):
    a, b = logits[row]
    c, d = logits[row + 1]
    return float(a) - float(b) - (float(c) - float(d))


def _paths(margin):
    return (margin > 1e-12).astype(np.int8) - (margin < -1e-12).astype(np.int8)


def _panel():
    rng = np.random.default_rng(7557)
    raw = [
        {
            "priority": rng.integers(-5, 6, (2, 2, 2, 7, 1024, 2)).astype(np.float32),
            "off": rng.integers(-5, 6, (1024, 2)).astype(np.float32),
        }
        for _ in range(2)
    ]
    margin = rng.integers(-2, 3, (2, 32, 2, 2, 2, 2, 2, 7, 10)).astype(float)
    # A hidden-truth flip with both corruption bits reversed leaves both
    # observed records unchanged. State three is the repaired clean input.
    margin[..., 3, :] = margin[..., 0, :]
    margin[..., 5, :] = margin[..., ::-1, 0, :]
    margin[..., 4, :] = margin[..., ::-1, 1, :]
    # Unit features with exactly representable option differences. Include
    # equal magnitudes, opposite signs and exact 4:1 cancellation.
    first = rng.integers(-8, 9, (32, 2, 2)) / 8
    first[0] = [[0.25, -1], [-1, 0.25]]
    records = np.stack([first, np.sqrt(1 - first**2)], axis=-1)
    query = np.array([[1.0, 0.0], [-1.0, 0.0]])
    for i, w in np.ndindex(32, 2):
        left, right = records[i, :, w] @ (query[0] - query[1])
        other_left, other_right = records[i, :, 1 - w] @ (query[0] - query[1])
        margin[:, i, ..., w, :, 7] = [
            (left + right) / 2,
            (other_left + right) / 2,
            right,
            (left + right) / 2,
            (left + other_right) / 2,
            (other_left + other_right) / 2,
            left,
        ]
    x = {
        "margin": margin,
        "paths": _paths(margin),
        "methods": np.asarray(READERS),
        "states": np.asarray(STATES),
    }
    return x, raw, records, query


class PriorityIndex(unittest.TestCase):
    def test_all_readers_and_observations(self):
        x, raw, records, query = _panel()
        z = policy.actions(x, raw)
        np.testing.assert_array_equal(z["readers"], READERS[:8])
        self.assertEqual(z["joint"].shape, (2, 8, 32, 8, 2, 2))
        self.assertEqual(z["alone"].shape, (2, 8, 32, 8, 2, 2))
        self.assertEqual(z["weighted"].shape, (2, 8, 32, 8, 2, 2, 2))
        self.assertEqual(z["past"].shape, (2, 32, 8, 2, 2))
        self.assertEqual(set(z["past"].flat), {0, 0.5, 1})
        for model, item, lang, alias, slip in np.ndindex(2, 32, 2, 2, 2):
            group = 4 * lang + 2 * alias + slip
            # Runner order is item, language, function, requested name,
            # slip and display. Evaluate only the two matching-name cases.
            row = 32 * item + 16 * lang + 8 * alias + 4 * alias + 2 * slip
            off = _gap(raw[model]["off"], row)
            panel = x["margin"][model, item, lang, alias, alias, slip]
            for a, b in np.ndindex(2, 2):
                left, right = records[item, 0, a], records[item, 1, b]
                strength_a = abs(left @ query[0] - left @ query[1])
                strength_b = abs(right @ query[0] - right @ query[1])
                select = (
                    0.5 if strength_a == strength_b else float(strength_a > strength_b)
                )
                self.assertEqual(z["past"][model, item, group, a, b], select)
                for reader in range(8):
                    key = model, reader, item, group
                    if reader == 7:
                        joint = _sign((left + right) @ (query[0] - query[1]))
                        past = _sign(left @ (query[0] - query[1]))
                        check = _sign(right @ (query[0] - query[1]))
                    else:
                        # Treat the observed second rule as clean. A mismatch
                        # therefore means the first record came from its rival.
                        joint = _sign(panel[b, int(a != b), reader])
                        past = _sign(panel[a, 6, reader])
                        check = _sign(panel[b, 2, reader])
                    self.assertEqual(z["joint"][key][a, b], joint)
                    self.assertEqual(z["alone"][key][0, a], past)
                    self.assertEqual(z["alone"][key][1, b], check)
                    for priority in (0, 1):
                        if reader == 7:
                            major, minor = (
                                (left, right) if priority == 0 else (right, left)
                            )
                            center = (4 * major + minor) / 5
                            score = center @ query[0] - center @ query[1]
                        else:
                            logits = raw[model]["priority"][
                                priority, int(b != a), a, reader
                            ]
                            score = _gap(logits, row)
                            if reader != 3:
                                score -= off
                        self.assertEqual(
                            z["weighted"][key][priority, a, b], _sign(score)
                        )

    def test_irrelevant_requests_and_control_rows(self):
        x, raw, _, _ = _panel()
        before = policy.actions(x, raw)
        for alias in (0, 1):
            x["margin"][:, :, :, alias, 1 - alias] = 999
            for i, lang, slip in np.ndindex(32, 2, 2):
                row = 32 * i + 16 * lang + 8 * alias + 4 * (1 - alias) + 2 * slip
                for capture in raw:
                    capture["priority"][..., row, 0] = 123
                    capture["off"][row, 1] = 234
        x["margin"][..., 8:] = -999
        x["paths"] = _paths(x["margin"])
        after = policy.actions(x, raw)
        for key in ("joint", "weighted", "alone", "past"):
            np.testing.assert_array_equal(before[key], after[key])

    def test_reject_truth_dependency_and_nonshared_selection(self):
        for state, reader in ((5, 0), (6, 7)):
            x, raw, _, _ = _panel()
            # Perturb either the equivalent joint history or the common selector.
            slot = x["margin"][0, 0, 0, 0, 0, 0, 0, state, reader:]
            slot[0] = (1 if slot[0] <= 0 else -1) if reader == 0 else 17
            x["paths"] = _paths(x["margin"])
            with self.assertRaises((ValueError, AssertionError)):
                policy.actions(x, raw)
