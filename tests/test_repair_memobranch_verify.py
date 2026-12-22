import unittest

import numpy as np
import rtm_repair_memobranch_policy as policy
import rtm_repair_memobranch_verify as verify


def panel():
    names = ("Miro", "Luma")
    headers = np.empty((32, 2, 2, 2), dtype="U40")
    for i, lang, mapping in np.ndindex(32, 2, 2):
        roles = (("function", "printed slip"), ("함수", "전표"))[lang]
        for j, name in enumerate(names):
            role = roles[j != mapping]
            headers[i, lang, mapping, j ^ (i % 2)] = (
                f'"{name}" = {role}',
                f'{role} ["{name}"]',
                f'"{name}" ({role})',
                f'{role} → "{name}"',
            )[i % 4]
    old = np.tile(np.eye(2), (32, 3, 1, 1))
    new = np.pad(old, ((0, 0), (0, 0), (0, 0), (0, 1)))
    old[:, 2, 1] = old[:, 2, 0]
    return {
        "aliases": np.tile(names, (32, 1)),
        "headers": headers,
        "display": np.array(list(np.ndindex(32, 2, 2, 2, 2, 2))),
        "styles": np.arange(32) % 16,
        "oldPhi": old,
        "testPhi": new,
    }


def capture():
    # The initial color question always chooses red. Swapping assignments
    # reveals the requested alias. The old function probe is always wrong.
    name = np.zeros((32, 2, 2, 2, 2))
    name[..., 0, 0] = [1, -1]
    color = np.zeros((32, 2, 2, 2, 2, 2))
    color[..., 0, 0] = [[2, 1], [2, 3]]
    logits = np.zeros((13, 2, 1024, 2), dtype=np.float32)
    x = logits.reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)
    # Off contradicts the printed slip. The smaller joint delta follows the
    # function result, allowing copy, baseline, raw and delta to be separated.
    x[0, ..., 0] = np.array([-4, 4])[:, None] * [1, -1]
    direction = np.array([1, -1]).reshape(2, 1, 1, 1, 1, 1, 1) * [1, -1]
    for j, scale in enumerate((1, 0, -1, 1, -1, 0, 1, -1, 0, 1), 1):
        x[j, ..., 0] = x[0, ..., 0] + scale * direction
    x[4, ..., 0] = direction
    return {"logits": logits, "name": name, "function": -name, "color": color}


class MemoBranchVerify(unittest.TestCase):
    def test_all_declarations_and_assignment_independence(self):
        d = panel()
        owner = verify._headers(d)
        np.testing.assert_array_equal(owner, np.tile([0, 1], (32, 2, 1)))
        d["headers"] = d["headers"][:, :, ::-1, ::-1]
        np.testing.assert_array_equal(verify._headers(d), ~owner)
        d["headers"][0, 0, 0, 1] = d["headers"][0, 0, 0, 0]
        with self.assertRaises(ValueError):
            verify._headers(d)

    def test_votes_and_recount(self):
        z = verify.decisions(panel(), [capture(), capture()])
        self.assertEqual(z["votes"].shape, (2, 32, 2, 2, 2, 2, 2, 16))
        self.assertEqual(z["votes"].dtype, np.int8)
        v = z["paths"][0, 0, 0, 0, 0, 0, 0]
        np.testing.assert_array_equal(
            v, [1, -1, 0, -1, 1, 1, 0, 1, 1, -1, -1, 0, 1, -1, 0, 1]
        )
        on = v.copy()
        on[8] = -1
        np.testing.assert_array_equal(z["votes"][0, 0, 0, 0, 0, 0, 0], on)
        off = np.full(16, -1)
        off[[7, 8]] = 1
        np.testing.assert_array_equal(z["votes"][0, 0, 0, 1, 0, 0, 0], off)
        y = verify.recount(z)
        # The unswapped color picks alias zero for either request. Both
        # mappings are therefore right for request zero only.
        np.testing.assert_array_equal(y["both"], [[1, 0, 1, 0.5]] * 2)
        np.testing.assert_array_equal(y["sourceValid"], True)
        np.testing.assert_array_equal(y["accuracy"][:, [0, 7, 8]], [[0.5, 1, 0.5]] * 2)
        np.testing.assert_array_equal(y["function"][:, [0, 2, 3]], [[1, 0.5, 0]] * 2)

    def test_color_ties_block_both_owners(self):
        r = capture()
        r["color"][0, 0, 0] = 0
        r["color"][0, 0, 0, 1, 1, 0] = 1e-12
        r["name"][0, 0, 0] = [[0, 0], [1e-12, 0]]
        r["function"][0, 0] = 0
        owner = verify._headers(panel())
        gates = verify._gates(r, owner)
        np.testing.assert_array_equal(gates[0, 0, :, 0], [[0, 1, 1, 0], [0, 1, 0, 0]])
        r["color"][0, 0, 0, 1, 1, 0] = 1.01e-12
        np.testing.assert_array_equal(verify._gates(r, owner)[0, 0, :, 0, 0], [1, 0])

    def test_asymmetric_synthetic_captures(self):
        d = panel()
        rng = np.random.default_rng(7508)
        raw = []
        for _ in range(2):
            r = {k: rng.normal(size=x.shape) for k, x in capture().items()}
            x = r["logits"]
            x[0, 1] = x[0, 0]
            x[7] = x[1]
            r.update(
                trainError=np.zeros(384),
                replayError=np.zeros(1024),
                ordinaryError=np.zeros(24),
                ordinaryFirst=np.arange(24),
                ordinaryLast=np.arange(24),
                native=x[0, 0].copy(),
                channels=np.zeros((2, 1024, 4)),
                parameters=np.ones(4),
            )
            raw.append(r)
        saved = policy.policy(d, raw)
        for name, value in verify.decisions(d, raw).items():
            np.testing.assert_array_equal(value, saved[name])

    def test_reject_nonfinite_and_incomplete_captures(self):
        d, r = panel(), capture()
        r["color"][0, 0, 1, 0, 0, 1] = np.inf
        with self.assertRaises(ValueError):
            verify.decisions(d, [r, capture()])
        with self.assertRaises(ValueError):
            verify.decisions(d, [capture()])
