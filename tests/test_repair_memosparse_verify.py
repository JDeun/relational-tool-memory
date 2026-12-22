"""R7736 synthetic transition laws, observed histories and response checks."""

import unittest

import numpy as np
import rtm_repair_memosparse_verify as audit


def _fixture():
    rate = np.repeat([0.30, 0.35, 0.40, 0.28, 0.33, 0.38], 8)
    cause = np.zeros((48, 64), np.int8)
    cause[1::2] = 1
    for row, d in enumerate([64, 32, 25, 39]):
        cause.reshape(6, 4, 2, 64)[:, row, :, d:] ^= 1
    start = np.zeros((48, 512, 2), np.int8)
    start[:, 1::2, 1] = 1
    truth = np.repeat(start[:, :, None], 64, axis=2)
    truth[:, :, ::2, 0] ^= 1
    sparse = [1, 3, 5, 8]
    slots = [
        sparse,
        sparse,
        sparse,
        [1, 3, 5, 7],
        [2, 4, 6, 8],
        [2, 3, 6, 7],
        [1, 4, 5, 8],
        sparse,
    ]
    schedule = np.tile([[t in when for when in slots] for t in range(1, 9)], (8, 1))
    # Every odd interval changes only the left bit, supporting cause zero.
    # No even interval distinguishes the two causes.
    decisions = np.zeros((48, 64, 8), bool)
    decisions[:, 1::8, :2] = True
    decisions[:, 3::8, :2] = True
    decisions[:, 5::8, :2] = True
    decisions[:, 1::2, 3] = True
    decisions[:, 3::4, 5] = True
    decisions[:, 1::4, 6] = True
    pick = np.empty((48, 512, 64, 8, 2), np.int8)
    held = np.repeat(start[:, :, None], 8, axis=2)
    inversion = np.zeros(48, bool)
    for i, seen in enumerate(schedule):
        held[:, :, seen] = truth[:, :, i, None]
        pick[:, :, i] = held
        if seen[7]:
            inversion.fill(False)
        else:
            inversion ^= cause[:, i] == 0
        decisions[:, i, 7] = inversion
    z = {
        "rate": rate,
        "cause": cause,
        "start": start,
        "truth": truth,
        "audit": schedule,
        "pick": pick,
        "reverse": np.broadcast_to(decisions[:, None], pick.shape[:-1]),
    }
    restored = pick[:, 0, :, :, 0] == truth[:, 0, :, None, 0]
    parity = restored ^ decisions
    vote = np.zeros((2, 4, 1024, 24), np.int8)
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for k, (l, r, rev) in enumerate(np.ndindex(2, 2, 2)):
            sign = 1 - 2 * (a ^ b ^ l ^ r ^ rev)
            vote[0, w, k::8, 0] = sign
            vote[1, w, k::8, 0] = -sign
    response = np.full((48, 8, 2, 24), 0.5)
    response[:, :, 0, 0] = parity.mean(1)
    response[:, :, 1, 0] = 1 - parity.mean(1)
    y = {
        "restore": restored.astype(float),
        "parity": parity.astype(float),
        "response": response,
    }
    return {"vote": vote}, z, y


class MemoSparseVerify(unittest.TestCase):
    def test_laws_match_matrix_powers_for_all_rates(self):
        xor = np.bitwise_xor.outer(np.arange(4), np.arange(4))
        for p in (0.3, 0.35, 0.4, 0.28, 0.33, 0.38):
            law = audit._likelihood(p)
            for j, c in enumerate((0, 2 * p - 0.5)):
                one = np.array([1 - 2 * p + c, p - c, p - c, c])[xor]
                for d in (1, 2, 3):
                    expected = np.linalg.matrix_power(one, d)[0]
                    np.testing.assert_allclose(
                        law[d - 1, j], expected, atol=1e-15, rtol=0
                    )
            np.testing.assert_array_equal(law[1, 0], law[1, 1])

    def test_all_48_cases_against_known_path(self):
        x, z, y = _fixture()
        audit.verify(x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(x, dict(z, audit=~z["audit"]), y)
        z["pick"][0, 0, 0, 0, 0] ^= 1
        with self.assertRaises(AssertionError):
            audit.verify(x, z, y)

    def test_switch_within_hidden_gap_and_observation_isolation(self):
        start = np.zeros((2, 1, 2), np.int8)
        truth = np.zeros((2, 1, 64, 2), np.int8)
        cause = np.zeros((2, 64), np.int8)
        cause[1, 38:] = 1
        z = audit.decisions(start, truth, [0.38, 0.38], cause)
        # Tick 39 is the second hidden tick. At tick 40 both versions
        # are observed, so the count in the privileged arm resets.
        np.testing.assert_array_equal(
            z["reverse"][:, 0, 37:40, 7], [[1, 0, 0], [1, 1, 0]]
        )
        np.testing.assert_array_equal(z["reverse"][:, 0, 41, 7], [1, 0])
        truth[1, 0, 38, 0] = 1
        b = audit.decisions(start, truth, [0.38, 0.38], cause)
        for m in (0, 1, 2, 7):
            np.testing.assert_array_equal(z["pick"][:, :, :, m], b["pick"][:, :, :, m])
            np.testing.assert_array_equal(z["reverse"][..., m], b["reverse"][..., m])
        self.assertFalse(np.array_equal(z["pick"][:, :, :, 3], b["pick"][:, :, :, 3]))

    def test_discount_reacts_and_skips_second_hidden_tick(self):
        start = np.zeros((1, 1, 2), np.int8)
        truth = np.zeros((1, 1, 64, 2), np.int8)
        truth[0, 0, 32::2, 0] = 1
        z = audit.decisions(start, truth, [0.4], np.zeros((1, 64), np.int8))
        v = z["reverse"][0, 0]
        self.assertTrue((v[:, 0] & ~v[:, 1]).any())
        self.assertFalse(v[6::8, :3].any())
        self.assertFalse(v[z["audit"]].any())


if __name__ == "__main__":
    unittest.main()
