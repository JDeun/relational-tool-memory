"""R5792 feasibility diagnostic using frozen decisions and no held-out outcomes."""

import hashlib
import json
import unittest
from itertools import product
from pathlib import Path

import numpy as np
from rtm_rounding_mixture import new_schedule

ROOT = Path(__file__).resolve().parents[1] / "research" / "results"
LOCKS = {
    "5789-regex-inputs": "db5244e9cf4e9e6bb615f7be68fdc7122d021207e926d9e6d151bc4b651c3ad7",
    "5790-regex-qwen": "6b55c81c38c82b6e20db9532e6a467807a5935da79d00f4f19ae75003a116fa9",
    "5791-regex-gemma": "772f97891e0a0a62a184d71d891a922b959795756847643caa42852b4b5ef5e3",
}
LOW, HIGH = 0.35, 1.0
HORIZON = 16
FEE = 0.02


def _read(stem, *keys):
    path = ROOT / f"rtm-autoresearch-{stem}.json"
    manifest = path.read_bytes()
    if hashlib.sha256(manifest).hexdigest() != LOCKS[stem]:
        raise ValueError("Unexpected manifest")
    doc = json.loads(manifest)
    raw = path.with_suffix(".npz")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != doc["raw"]:
        raise ValueError("Unexpected archive")
    with np.load(raw, allow_pickle=False) as archive:
        return doc, tuple(archive[key] for key in keys)


def _matrix(decisions, c2, c3):
    """Cost conditional on the resolved report and next match, in that order.

    Reports are indexed [changed, retained]. The cost tables are indexed
    [retained, changed], so reverse their rows for a binary next-match index.
    """
    use = decisions[..., 0, None, None].astype(bool)
    first = decisions[..., 1:3]
    later = decisions[..., 3:5]
    start = np.where(use, c2[::-1].T[first], c3[::-1].T[first])
    repeat = c3[::-1].T[later]
    return (FEE * use + start + (HORIZON - 1) * repeat) / HORIZON


def _upper(delta):
    # A bilinear function on a rectangle attains its extrema at its corners.
    # Allow every row to choose both endpoints separately, even if a given
    # pairing is infeasible under the shared latent path.
    weights = np.array([[1 - p, p] for p in (LOW, HIGH)])
    corners = np.einsum("ij,...jk,lk->...il", weights, delta, weights)
    return corners.max(axis=(-1, -2)).mean(axis=-1)


class TestGateBounds(unittest.TestCase):
    def test_generator_domain(self):
        # Exercise all endpoints, including the closure of half-open intervals.
        # No sampling from the experiment seed or reconstruction of actual paths.
        combinations = np.array(list(product((0, 1), repeat=3)))
        n = len(combinations)
        calls = []

        class Endpoints:
            def uniform(self, low, high, size):
                calls.append((low, high))
                side = combinations[:, int(low > 0.6)]
                return np.where(side, high, low).reshape(size)

            def integers(self, low, high=None, size=None):
                if high is None:
                    return combinations[:, 2].reshape(size)
                return np.where(combinations[:, 0], low, high - 1).reshape(size)

        paths = new_schedule(Endpoints(), n)
        self.assertEqual(calls, [(LOW, 0.60), (0.93, HIGH)] * 4)
        self.assertEqual(paths.shape, (4 * n, 33))
        self.assertGreaterEqual(paths.min(), LOW - 1e-15)
        self.assertLessEqual(paths.max(), HIGH + 1e-15)
        np.testing.assert_allclose(paths[:, 31:].min(axis=0), LOW)
        np.testing.assert_allclose(paths[:, 31:].max(axis=0), HIGH)

    def test_locked_policies(self):
        inputs, (c2, c3) = _read("5789-regex-inputs", "c2", "c3")
        for stem, counts in (
            ("5790-regex-qwen", [44, 48, 62]),
            ("5791-regex-gemma", [33, 33, 37]),
        ):
            doc, (actions, probabilities) = _read(stem, "decisions", "probabilities")
            self.assertEqual(doc["inputs"], inputs["raw"])
            self.assertEqual(doc["horizon"], HORIZON)
            self.assertEqual(doc["fee"], FEE)
            self.assertEqual(doc["arms"][0], "hidden")
            self.assertEqual(doc["weights"][0], "estimated")
            self.assertEqual(doc["rules"][2:], ["selective", "ignoreBudgetChange"])
            d = actions[:, 0, 0, 2:4, 0]
            self.assertEqual(d.shape, (3, 2, 2048, 5))
            self.assertTrue(np.isin(d[..., 0], (0, 1)).all())
            self.assertTrue(np.isin(d[..., 1:], (0, 1, 2)).all())
            # Re-evaluate both alternatives using the frozen predicted weights.
            est = probabilities[:, 8192:10240, 0]
            w, q0, q1 = np.moveaxis(est, -1, 0)
            q = (1 - w) * q0 + w * q1
            no = q[..., None] * c3[0] + (1 - q[..., None]) * c3[1]
            skip = no.argmin(-1)
            ask = np.zeros_like(w)
            ignore = np.zeros_like(w)
            for branch, (mass, rate) in enumerate(((1 - w, q0), (w, q1))):
                first = rate[..., None] * c2[0] + (1 - rate[..., None]) * c2[1]
                later = rate[..., None] * c3[0] + (1 - rate[..., None]) * c3[1]
                ask += mass * (first.min(-1) + 15 * later.min(-1))
                ignore += mass * 16 * later.min(-1)
                for offset, cost in ((1, first), (3, later)):
                    wanted = np.where(
                        d[..., 0], cost.argmin(-1)[:, None], skip[:, None]
                    )
                    np.testing.assert_array_equal(d[..., branch + offset], wanted)
            for i, total in enumerate((ask, ignore)):
                np.testing.assert_array_equal(
                    d[:, i, :, 0], total + FEE + 1e-12 < 16 * no.min(-1)
                )
            self.assertTrue((d[:, 0, :, 0] <= d[:, 1, :, 0]).all())
            differs = (d[:, 0] != d[:, 1]).any(-1)
            np.testing.assert_array_equal(differs.sum(-1), counts)
            np.testing.assert_array_equal(differs, d[:, 0, :, 0] != d[:, 1, :, 0])
            costs = _matrix(d, c2, c3)
            upper = _upper(costs[:, 1] - costs[:, 0])
            self.assertTrue((upper < 0.001).all())
            if __name__ == "__main__":
                for i, value in enumerate(upper):
                    print(
                        f"{stem} seed {inputs['seeds'][i]}  changed {counts[i]}/2048  upper {value:.12f}"
                    )

    def test_closed_form_matches_explicit_branches(self):
        rng = np.random.default_rng(579200)
        d = rng.integers(3, size=(2, 100, 5))
        d[..., 0] %= 2
        skip = d[..., 0] == 0
        d[skip, 2:] = d[skip, 1, None]
        c2, c3 = rng.random((2, 2, 3))
        a, b = _matrix(d, c2, c3)
        samples = []
        for p, q in product((LOW, 0.54, 0.94, HIGH), repeat=2):
            value = np.zeros((2, 100))
            for branch, weight in enumerate((1 - p, p)):
                first = d[..., 1 + branch]
                later = d[..., 3 + branch]
                x = q * c2[0, first] + (1 - q) * c2[1, first]
                y = q * c3[0, later] + (1 - q) * c3[1, later]
                value += weight * np.where(skip, y, (FEE + x + 15 * y) / 16)
            samples.append(value[1] - value[0])
        np.testing.assert_allclose(
            _upper(b - a), np.max(samples, axis=0).mean(), atol=1e-14, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
