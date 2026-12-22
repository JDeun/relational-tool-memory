"""R7851. Synthetic gate parameters, tie handling and clean version scores."""

import unittest

import numpy as np
import rtm_repair_memopickgate_verify as v


def _inputs():
    rng = np.random.default_rng(7851)
    key = rng.normal(size=(64, 2, 2, 2, 2, 3, 19))
    key[:, :, :, :, 1] = -key[:, :, :, :, 0]
    runs = np.zeros((64, 4, 3), dtype=int)
    vote = rng.integers(-1, 2, (2, 64, 2, 2, 2, 11), dtype=np.int8)
    for i in range(64):
        # Change which probe is useful within every pair of tools.
        useful = i % 2
        runs[i, 1 + useful, 2] = 5
        other = 1 - useful
        key[i, other] = key[i, other, 0, 0].copy()
        vote[:, i, other] = vote[:, i, other, 0, 0, None, None, :].copy()
    raw = []
    products = key[..., [0, 0, 1], :] * key[..., [1, 2, 2], :]
    features = (
        np.concatenate((abs(key), products), axis=-2)
        .reshape(-1, 114)
        .astype(np.float32)
    )
    for m in range(2):
        trace = {}
        x = features
        for idx, n in [(0, 16), (2, 3)]:
            w = rng.normal(scale=0.05, size=(n, x.shape[-1])).astype(np.float32)
            b = rng.normal(scale=0.05, size=n).astype(np.float32)
            if m == 1 and idx == 2:
                w.fill(0)
                b[:] = [2, 2, 0]
            trace[f"internal_weights_{idx}_weight"] = w
            trace[f"internal_weights_{idx}_bias"] = b
            x = np.einsum("ni,ji->nj", x, w) + b
            x = np.tanh(x) if idx == 0 else np.exp(x)
        trace["gate"] = np.zeros((64, 2, 2, 2, 2, 4, 3), dtype=np.float32)
        trace["gate"][..., 0, :] = (x / x.sum(-1, keepdims=True)).reshape(
            64, 2, 2, 2, 2, 3
        )
        raw.append(trace)
    return {"testKey": key, "runs": runs.astype(str)}, raw, {"vote": vote}


def _oracle(d, raw, z):
    gate = np.stack([r["gate"][..., 0, :].astype(float).mean(-2) for r in raw])
    gate /= gate.sum(-1, keepdims=True)
    extra = np.zeros((*gate.shape[:-1], 2))
    for idx in np.ndindex(*gate.shape[:-1]):
        p = gate[idx]
        signed = z["vote"][idx][5:8]
        extra[idx] = signed[p == p.max()].mean(), p @ signed
    weights = np.zeros((2, 16, 2, 3))
    groups = np.zeros((2, 16, 2, 13))
    for i, j, k, t in np.ndindex(16, 2, 2, 2):
        a = 4 * i + j
        row = d["runs"][a, 1 + k]
        useful = int(row[1] != row[2])
        weights[:, i, useful] += gate[:, a, k, t, t] / 4
        signed = np.hstack((z["vote"][:, a, k, t, t], extra[:, a, k, t, t]))
        groups[:, i, useful] += (1 + (1 - 2 * t) * signed) / 8
    return {"gate": gate, "extra": extra}, {
        "weights": weights,
        "groups": groups,
        "summary": groups.mean(1),
        "weightMean": weights.mean(1),
    }


class TestReadoutGate(unittest.TestCase):
    def test_independent_paths(self):
        d, raw, z = _inputs()
        x, y = _oracle(d, raw, z)
        result = v.verify(d, raw, z, x, y)
        np.testing.assert_allclose(result["groups"][:, :, 0], 0.5)
        np.testing.assert_allclose(result["weights"].sum(-1), 1.0)
        np.testing.assert_allclose(
            result["groups"][1, ..., 11], result["groups"][1, ..., 5:7].mean(-1)
        )

    def test_close_gate_keeps_recorded_ranking(self):
        d, raw, z = _inputs()
        z["vote"][1, ..., 5:8] = [1, -1, 0]
        gate, extra = v.decisions(d, raw, z)
        np.testing.assert_array_equal(extra[1], 0)
        np.testing.assert_array_equal(gate[1, ..., 0], gate[1, ..., 1])
        raw[1]["gate"][..., 0, 0] += 2e-7
        raw[1]["gate"][..., 0, 1] -= 2e-7
        _, extra = v.decisions(d, raw, z)
        np.testing.assert_array_equal(extra[1, ..., 0], 1)
        self.assertTrue((extra[1, ..., 1] > 0).all())

    def test_inconsistent_weights_or_gate(self):
        d, raw, z = _inputs()
        raw[0]["internal_weights_2_bias"][1] += 1
        with self.assertRaises(AssertionError):
            v.decisions(d, raw, z)
        d, raw, z = _inputs()
        raw[0]["gate"][7, 1, 1, 0, 1, 0, 1] += 0.001
        with self.assertRaises(AssertionError):
            v.decisions(d, raw, z)

    def test_corrupt_score_or_invalid_stratum(self):
        d, raw, z = _inputs()
        x, y = _oracle(d, raw, z)
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, x, dict(y, weightMean=y["weightMean"] + 0.01))
        d["runs"][0, 1, 2] = "0"
        with self.assertRaises(AssertionError):
            v.verify(d, raw, z, x, y)
