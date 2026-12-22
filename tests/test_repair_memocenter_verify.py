"""Synthetic centered feedback captures, displayed name gates and signed style tests."""

import unittest

import numpy as np
import rtm_repair_memocenter_verify as audit


def _fixture():
    headers = np.empty((32, 2, 2, 2), dtype="U48")
    aliases = ("Hira", "Povu")
    for lang, roles in enumerate((("function", "printed slip"), ("함수", "전표"))):
        for m in range(2):
            headers[:, lang, m] = [
                f'"{aliases[m ^ j]}" = {role}' for j, role in enumerate(roles)
            ]
    phi = np.tile(np.eye(2), (32, 3, 1, 1))
    phi[:, 2] = phi[:, 2, ::-1].copy()
    d = {
        "aliases": np.tile(aliases, (32, 1)),
        "headers": headers,
        "styles": np.arange(32) % 16,
        "testPhi": phi,
        "slope": np.array([[1.0, 1.0], [0.0, 0.0]]),
    }
    name = np.zeros((32, 2, 2, 2, 2))
    name[..., 1, 1] = [1, -1]
    # Off follows the slip. The change follows the world, even when it is
    # too small to flip the preference in the full answer.
    off = np.zeros((1024, 2))
    off[1::2, 1] = np.tile([3, -3], 256)
    logits = np.broadcast_to(off, (7, 7, 2, 1024, 2)).copy()
    for condition, direction in enumerate((1, -1, 0, 1, 1, -1, 1)):
        effect = direction * np.array([[1], [-1]])
        logits[condition, 0, :, 1::2, 1] += effect
        logits[condition, 2, :, 1::2, 1] -= effect
        logits[condition, 3] = 0
        logits[condition, 3, :, 1::2, 1] = -effect
        logits[condition, 4, :, 1::2, 1] -= effect
    raw = [
        {"name": name.copy(), "off": off.copy(), "logits": logits.copy()}
        for _ in range(2)
    ]
    rows = np.asarray(list(np.ndindex((32, 2, 2, 2, 2, 2))))
    i, lang, m, k, s, _ = rows.T
    mask = (lang == i % 2) & (m == k) & (m == i // 2 % 2) & (s == i // 4 % 2)
    idx = d["liveRows"] = np.flatnonzero(mask)
    w = d["liveWorld"] = i[idx] // 8 % 2
    for r in raw:
        r.update(
            liveLogits=np.stack([off[idx], logits[0, 0, w, idx]]),
            liveNorm=np.repeat([[0.0], [1.0]], 64, axis=1),
            liveError=np.zeros((2, 64, 2)),
            channels=np.zeros((2, 7, 1024, 4)),
            scale=np.ones((7, 4, 2, 1024, 2)),
        )
    return d, raw


class MemoCenterVerify(unittest.TestCase):
    def test_all_conditions_and_control_paths(self):
        d, raw = _fixture()
        z = audit.decisions(d, raw)
        np.testing.assert_array_equal(z["use"][0, 0, 0], np.eye(2, dtype=bool))
        np.testing.assert_array_equal(z["use"][1], False)
        np.testing.assert_array_equal(z["follow"][1, 1, 0], np.eye(2, dtype=bool))
        np.testing.assert_array_equal(z["votes"][1, :, :, :, :, 1], -1)
        direct = z["paths"][0, 0, 0, 0, 0, 1, 0]
        np.testing.assert_array_equal(direct[0], [1, 0, -1, -1, -1, 0, 0, -1, -1, -1])
        np.testing.assert_array_equal(direct[:, 0], [1, -1, 0, 1, 1, -1, 1])
        np.testing.assert_array_equal(direct[:, 7], [-1, 0, -1, -1, 0, 1, -1])
        np.testing.assert_array_equal(
            z["paths"][0, 0, 0, 0, 0, 1, 1, :, 7], -direct[:, 7]
        )
        np.testing.assert_array_equal(z["paths"][..., 3, :], z["paths"][..., 0, :])

    def test_function_and_routed_credit(self):
        d, raw = _fixture()
        z = audit.decisions(d, raw)
        y = audit.recount(z)
        np.testing.assert_array_equal(
            y["function"][:, 0], [[1, 0.5, 0, 0, 0, 0.5, 0.5, 0, 0.5, 0.5]] * 2
        )
        np.testing.assert_array_equal(y["accuracy"][0], 0.5 + y["function"][0] / 2)
        np.testing.assert_array_equal(y["accuracy"][1], 0.75)
        np.testing.assert_array_equal(y["different"], 512)
        np.testing.assert_array_equal(y["adjusted"], 32 / 65536)
        np.testing.assert_array_equal(y["passed"], True)
        z["stats"] = np.zeros((2, 8))
        y.update(
            active=np.zeros((2, 2), dtype=int),
            spread=np.zeros((2, 2)),
            extreme=np.zeros(2),
            unsaturated=np.zeros(2, dtype=bool),
        )
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, different=np.array([511, 512])))

    def test_conflicting_trace_for_same_observations(self):
        d, raw = _fixture()
        raw[1]["logits"][4, 1, 0, 0, 0] += 2
        z = audit.decisions(d, raw)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, audit.recount(z))

    def test_saturation_mask_count_and_empty_groups(self):
        _, raw = _fixture()
        r = raw[0]
        z, s = r["channels"][:, 0], r["scale"][0, 0]
        z[:, :, ::2] = 3
        z[:, 4:8, 1::2] = 1
        s[:, 4:8] = 2
        n, rate, std, ok = audit._saturation(r)
        np.testing.assert_array_equal(n, 0)
        np.testing.assert_array_equal(std, 0)
        self.assertEqual(rate, 0)
        self.assertFalse(ok)
        z[:, :4, 1::2] = 1
        z[:, 12:14, 1] = 1
        s[0, :4] = 1.25
        s[1, :4] = 0.75
        n, rate, std, ok = audit._saturation(r)
        np.testing.assert_array_equal(n, [12, 8])
        self.assertEqual(rate, 0)
        np.testing.assert_allclose(std, [np.sqrt(1 / 24), 0.25])
        self.assertTrue(ok)
        s[1, 13, 0] = 1.99
        _, rate, _, ok = audit._saturation(r)
        self.assertEqual(rate, 0.05)
        self.assertFalse(ok)
        z[:, :, 3] = 0
        s[1, 13, 0] = 1
        self.assertFalse(audit._saturation(r)[3])

    def test_live_reconstruction_and_threshold(self):
        d, raw = _fixture()
        r = raw[0]
        r["liveLogits"][0, 0, 0] = 0.003
        r["liveLogits"][1, 23, 0] += 0.001
        with self.assertRaises(AssertionError):
            audit._live(d, r)
        r["liveError"][0, 0, 0] = 0.003
        r["liveError"][1, 23, 0] = 0.001
        np.testing.assert_array_equal(audit._live(d, r), [0.003, 0.001])
        r["liveLogits"][0, 0, 0] = 0.00301
        r["liveError"][0, 0, 0] = 0.00301
        with self.assertRaises(ValueError):
            audit._live(d, r)
        with self.assertRaises(AssertionError):
            audit._live(dict(d, liveRows=d["liveRows"][::-1]), r)

    def test_distinguish_train_mean_from_disabled(self):
        d, raw = _fixture()
        raw[0]["logits"][:, 5] = raw[0]["logits"][:, 0]
        z = audit.decisions(d, raw)
        y = audit.recount(z)
        np.testing.assert_array_equal(y["different"], [0, 512])
        self.assertFalse(y["passed"][0, 4])
        self.assertTrue(y["passed"][0, 3])

    def test_header_swap_and_tie_threshold(self):
        d, raw = _fixture()
        d["headers"] = d["headers"][:, :, ::-1, ::-1]
        raw[0]["logits"][0, 3, 0, 1, 1] = 1e-12
        raw[0]["logits"][0, 3, 0, 3, 1] = -1.1e-12
        z = audit.decisions(d, raw)
        np.testing.assert_array_equal(z["use"][0, 0, 0], ~np.eye(2, dtype=bool))
        np.testing.assert_array_equal(z["paths"][0, 0, 0, 0, 0, :, 0, 0, 3], [0, -1])
        raw[0]["off"][3, 1] = np.inf
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)

    def test_readout_changes_one_slot_only(self):
        d, raw = _fixture()
        before = audit.decisions(d, raw)["paths"]
        item, lang, alias, asked, slip = 13, 1, 0, 1, 1
        row = 32 * item + 16 * lang + 8 * alias + 4 * asked + 2 * slip
        raw[1]["logits"][4, 1, 0, row + 1, 0] += 2
        after = audit.decisions(d, raw)["paths"]
        idx = (1, item, lang, alias, asked, slip, 0, 4, 1)
        np.testing.assert_array_equal(np.argwhere(after != before), [idx])
        self.assertEqual(after[idx], -1)

    def test_paired_styles_and_language_veto(self):
        delta = np.zeros((2, 32, 2, 8), dtype=np.int64)
        delta[0, :, 0, 0] = 2
        delta[0, :16, :, 1] = 1
        delta[1, :16, :, 0] = 2
        delta[1, 16:, :, 0] = -2
        delta[1, :10, :, 1] = 1
        adjusted, passed = audit._paired(delta)
        self.assertEqual(adjusted[0, 0], 32 / 65536)
        self.assertEqual(adjusted[1, 0], 1)
        self.assertFalse(passed[0, 0])
        self.assertTrue(passed[0, 1])
        self.assertFalse(passed[1, 1])


if __name__ == "__main__":
    unittest.main()
