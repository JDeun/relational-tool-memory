"""Independent R5789 audit from observed signatures and the frozen R5779 fit."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "research/results"
ARCHIVE = RESULTS / "rtm-autoresearch-5789-regex-inputs.npz"
SOURCE = "95cfcf19a069ff7e432eef2f687e6be6dbc05492fc7425b944dcd3ac6aa65e07"
TOOL = "a1e144225539baf1b604c3fd26cef44a121bfe622a09d945ddf65a0fd046788f"
TIMES = (0, 7, 15, 23, 29, 30, 31, 32)
SEEDS = (57791, 57792, 57793)


def _locked(stem, digest):
    path = RESULTS / f"rtm-autoresearch-{stem}.json"
    content = path.read_bytes()
    np.testing.assert_equal(hashlib.sha256(content).hexdigest(), digest)
    raw = path.with_suffix(".npz")
    np.testing.assert_equal(
        hashlib.sha256(raw.read_bytes()).hexdigest(), json.loads(content)["raw"]
    )
    return np.load(raw, allow_pickle=False)


def _binary(a, shape):
    np.testing.assert_equal(a.shape, shape)
    np.testing.assert_equal(a.dtype, np.dtype("uint8"))
    np.testing.assert_array_less(a.max(), 2)


def _ledgers(x, codes, train, test):
    """Decode both signatures independently so the archived match flag isn't trusted."""
    _binary(x, (train + 3 * test, 31, 9))
    _binary(codes, (8, 4))
    lookup = {bytes(row): i for i, row in enumerate(codes)}
    np.testing.assert_equal(len(lookup), 8)
    table = np.full(16, -1, dtype=int)
    for word, idx in lookup.items():
        table[sum(b << j for j, b in enumerate(word))] = idx
    packed = np.packbits(
        x[:, :, :8].reshape(len(x), 31, 2, 4), axis=-1, bitorder="little"
    )
    indices = table[packed[..., 0]]
    np.testing.assert_array_less(-1, indices.min())
    same = indices[:, :, 0] == indices[:, :, 1]
    np.testing.assert_array_equal(x[:, :, 8], same)
    clean, bad, replay = np.split(x[train:], 3)
    np.testing.assert_array_equal(replay, clean)
    np.testing.assert_array_equal(bad[:, :-1], clean[:, :-1])
    np.testing.assert_array_equal(bad[:, -1, :4], clean[:, -1, :4])
    for before, after in zip(clean[:, -1], bad[:, -1], strict=True):
        old = lookup[bytes(before[:4])]
        replacement = (old + 1) % 8 if np.array_equal(before[:4], before[4:8]) else old
        np.testing.assert_array_equal(after[4:8], codes[replacement])
    return same


def _reports(codes, reports, query, expected, n):
    _binary(expected, (n, 2))
    for a, shape, limit in ((reports, (n, 2), 8), (query, (n,), 4)):
        np.testing.assert_equal(a.shape, shape)
        np.testing.assert_equal(a.dtype.kind, "i")
        np.testing.assert_array_less(-1, a.min())
        np.testing.assert_array_less(a.max(), limit)
    for (i, j), action, answer in zip(reports, query, expected, strict=True):
        left, right = codes[i], codes[j]
        np.testing.assert_equal(bool(i != j), True)
        first = next(k for k in range(4) if left[k] != right[k])
        np.testing.assert_equal(action, first)
        np.testing.assert_array_equal(answer, [left[first], right[first]])


def _inference(same, theta, prior):
    """Sequential Bayesian updates, then marginalize a joint two-bit distribution."""
    np.testing.assert_equal(same.shape, (len(same), 31))
    np.testing.assert_equal(theta.shape, (len(prior), 33))
    np.testing.assert_array_less(0, theta)
    np.testing.assert_array_less(theta, 1)
    np.testing.assert_array_less(0, prior)
    np.testing.assert_allclose(prior.sum(), 1, atol=1e-12, rtol=0)
    post = np.tile(prior, (len(same), 1))
    for t, bit in enumerate(same.T):
        post *= np.where(bit[:, None], theta[:, t], 1 - theta[:, t])
        post /= post.sum(axis=1, keepdims=True)
    relations = np.einsum("nk,kt->nt", post, theta[:, TIMES])
    state = np.hstack((np.where(same[:, -8:], 1.0, -1.0), 2 * relations - 1))
    next_two = theta[:, -2:]
    choices = np.stack((1 - next_two, next_two), axis=-1)
    joint = np.einsum("nk,ka,kb->nab", post, choices[:, 0], choices[:, 1])
    marginals = joint.sum(axis=2)
    base = np.column_stack((marginals[:, 1], joint[:, :, 1] / marginals))
    return state, base


class ArchivedInputsAudit(unittest.TestCase):
    def test_registered_inputs(self):
        if not ARCHIVE.is_file():
            self.skipTest("R5789 inputs not archived")
        with (
            np.load(ARCHIVE, allow_pickle=False) as data,
            _locked("5779-rounding-mixture", SOURCE) as source,
            _locked("5781-regex-discovery", TOOL) as tool,
        ):
            self.assertEqual(data["run"].item(), 5789)
            self.assertEqual(
                data["registration"].item(), "ca6d7fa509361910152cd8b4b0956c09e4e45f80"
            )
            self.assertEqual(data["source"].item(), SOURCE)
            self.assertEqual(data["tool"].item(), TOOL)
            np.testing.assert_array_equal(data["times"], TIMES)
            np.testing.assert_array_equal(data["seeds"], SEEDS)
            np.testing.assert_array_equal(source["seeds"], SEEDS)
            np.testing.assert_array_equal(data["sizes"], (8192, 2048, 2048, 2048))
            _binary(data["labels"], (8192, 2))
            codes = tool["old"]
            same = _ledgers(data["x"], codes, 8192, 2048)
            _reports(codes, data["reports"], data["query"], data["expected"], 2048)
            states, base = data["states"], data["base"]
            for a, width in ((states, 16), (base, 3)):
                self.assertEqual(a.shape, (3, 14336, width))
                self.assertEqual(a.dtype, np.dtype("float64"))
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(a[:, 8192:10240], a[:, -2048:])
            theta, mixture = source["component"], source["mixture"]
            self.assertEqual(theta.shape, (3, 2, 13, 33))
            self.assertEqual(mixture.shape, (3, 2, 13))
            for seed in range(3):
                s, b = _inference(same, theta[seed, 1], mixture[seed, 1])
                np.testing.assert_allclose(states[seed], s, rtol=0, atol=1e-12)
                np.testing.assert_allclose(base[seed], b, rtol=0, atol=1e-12)


class SyntheticInputsAudit(unittest.TestCase):
    def setUp(self):
        self.codes = np.array(
            [list(map(int, f"{j:04b}")) for j in range(8)], dtype=np.uint8
        )

    def test_conditionals_and_channels(self):
        theta = np.full((2, 33), 0.5)
        theta[:, [0, 31, 32]] = [[0.75, 0.75, 0.25], [0.25, 0.25, 0.75]]
        bits = np.zeros((2, 31), dtype=bool)
        bits[0, 0] = bits[1, -1] = True
        states, base = _inference(bits, theta, np.array([0.5, 0.5]))
        np.testing.assert_array_equal(states[0, :8], [-1] * 8)
        np.testing.assert_array_equal(states[1, :8], [-1] * 7 + [1])
        np.testing.assert_array_equal(states[0, 8:], [0.25, 0, 0, 0, 0, 0, 0.25, -0.25])
        np.testing.assert_allclose(
            base, [[5 / 8, 1 / 2, 3 / 10], [3 / 8, 7 / 10, 1 / 2]]
        )

    def test_corruption_and_replay(self):
        clean = np.zeros((2, 31, 9), dtype=np.uint8)
        clean[:, :, 8] = 1
        clean[0, -1, :8] = np.tile(self.codes[7], 2)
        clean[1, -1, 4:] = [*self.codes[3], 0]
        broken = clean.copy()
        broken[:, -1, 4:8] = self.codes[0]
        broken[:, -1, 8] = [0, 1]
        x = np.concatenate([clean[:1], clean, broken, clean])
        _ledgers(x, self.codes, 1, 2)
        for row, step, column in ((0, 5, 8), (3, -1, 7), (4, 2, 0), (6, -1, 6)):
            wrong = x.copy()
            wrong[row, step, column] ^= 1
            with self.assertRaises(AssertionError):
                _ledgers(wrong, self.codes, 1, 2)

    def test_first_differing_probe(self):
        reports = np.array([[1, 7], [6, 5]])
        replies = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        _reports(self.codes, reports, np.array([1, 2]), replies, 2)
        with self.assertRaises(AssertionError):
            _reports(self.codes, reports, np.array([2, 2]), replies, 2)
        with self.assertRaises(AssertionError):
            _reports(self.codes, reports, np.array([1, 2]), 1 - replies, 2)
