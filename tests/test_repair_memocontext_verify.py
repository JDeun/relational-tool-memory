"""Synthetic controls for the metric-only context replacements in R7742."""

import unittest

import numpy as np
import rtm_repair_memocontext_verify as audit
from test_repair_memoselective_verify import _fixture as previous


def _fixture():
    _, old, raw, prior, _ = previous()
    # One symbolic, one positional and two numeric coordinates. Only
    # the first hidden coordinate affects the hand-computed metric.
    phi = np.zeros((64, 2, 2, 2, 4))
    phi[:, :, 0, 0] = 1
    phi[:, :, 0, 1] = -1
    phi[:, :, 1, 0] = [0.125, 0.0625, 0.1875, 0.0625]
    d = {"testPhi": phi, "oldPhi": phi[..., :2], "baseWidth": np.array(1)}
    source = []
    coeff = np.array([0.125, 0.75, -0.625, 0.5])
    context = np.zeros((8, 2))
    context[0, 0] = 1
    metric = np.zeros((4, 8))
    metric[:, 0] = coeff
    hidden = np.tile([1.0, -1.0], (1024, 1))
    hidden[512:] *= -1
    prior_h = np.tile([[2.0, 1.0], [0.0, -1.0]], (512, 1))
    target = np.empty((4, 1024))
    sides = np.empty((4, 1024, 2))
    for w, (a, b) in enumerate(np.ndindex(2, 2)):
        for i, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
            sides[w, i::8] = [1 - 2 * (a ^ lf), 1 - 2 * (b ^ rf)]
            target[w, i::8] = 1 - 2 * (a ^ b ^ lf ^ rf ^ rev)

    def evidence(code):
        gain = 1 + 0.5 * np.tanh(np.tanh(code[:, None]) * coeff)
        channels = np.column_stack(
            (gain[:, 0] / 8, gain[:, 1] / 16, (3 * gain[:, 2] + gain[:, 3]) / 16)
        )
        return (sides[..., None] * channels[None, :, None]).astype(np.float32)

    zero = evidence(np.zeros(1024))
    mean = evidence(np.full(1024, np.sqrt(2.0)))
    active = evidence(hidden[:, 0])
    other = evidence(-hidden[:, 0])
    margins = np.zeros((2, 4, 1024, 36))
    vote = np.zeros(margins.shape, np.int8)
    vote[..., :18] = prior["vote"][..., :18]
    vote[..., 11] = target
    for m, r in enumerate(raw):
        source.append(
            {
                "h": prior_h.copy(),
                "internal_context_weight": context.copy(),
                "internal_metric_weight": metric.copy(),
            }
        )
        r.update(
            h=hidden.copy(),
            frozen_internal_context_weight=context.copy(),
            frozen_internal_metric_weight=metric.copy(),
            signals=np.concatenate((zero, active), -1),
            contextSignal=np.stack([zero, mean, other], 1),
        )
        g = np.zeros((4, 3, 4, 1024, 2), np.float32)
        g[:, 0, 0, :, 0] = 4 * target
        g[:, 1, 2, :, 0] = 4 * target
        r["contextLogits"] = g
        margins[m, ..., 24] = target
        margins[m, ..., 25] = -target
        # The old synthetic fit has exactly one nonzero coefficient, (2,0).
        for c, signal in enumerate((active, zero, mean, other)):
            e = abs(signal.astype(float))
            pair = 0.25 * np.tanh(16 * e[:, :, 0, 2]) * np.tanh(16 * e[:, :, 1, 0])
            for j in range(2):
                col = 18 + j if c == 0 else 26 + c + 3 * j
                margins[m, ..., col] = target * pair * prior["kernel"][m, j, 2, 0]
            if c:
                margins[m, ..., 32 + c] = target * e.sum(-1).prod(-1)
    vote[..., 18:] = np.sign(margins[..., 18:])
    vote[..., 20:24] = target[..., None]
    z = {"vote": vote, "kernel": prior["kernel"], "margins": margins}
    scores = np.array(
        [
            1,
            1,
            0.5,
            1,
            0.5,
            0.5,
            0.5,
            0.5,
            1,
            0,
            1,
            1,
            1,
            1,
            0,
            0.5,
            1,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0.5,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1.0,
        ]
    )
    mirrored = scores.copy()
    mirrored[:11] = 1 - scores[:11]
    mirrored[13:19] = 1 - scores[13:19]
    mirrored[27:30] = 0
    overall = np.stack([scores, mirrored])
    y = {
        "overall": overall,
        "groups": np.repeat(overall[:, None], 16, 1),
        "language": np.repeat(overall[:, None], 2, 1),
        "domain": np.repeat(overall[:, None], 2, 1),
    }
    return d, source, old, raw, z, y


class MemoContextVerify(unittest.TestCase):
    def test_all_contexts_and_readouts(self):
        d, source, old, raw, z, y = _fixture()
        audit.verify(d, source, old, raw, z, y)
        z["margins"][1, 1, 13, 29] += 1e-4
        with self.assertRaises(AssertionError):
            audit.verify(d, source, old, raw, z, y)

    def test_detect_context_swap_and_wrong_original(self):
        d, source, _, raw, _, _ = _fixture()
        r = raw[0]
        r["contextSignal"] = r["contextSignal"][:, [0, 2, 1]]
        with self.assertRaises(AssertionError):
            audit._check_context(d, source[0], r)
        r["contextSignal"] = r["contextSignal"][:, [0, 2, 1]]
        r["signals"][0, 0, 1, 4] += 0.01
        with self.assertRaises(AssertionError):
            audit._check_context(d, source[0], r)

    def test_verify_previous_mean_and_weight_source(self):
        d, source, _, raw, _, _ = _fixture()
        source[0]["h"][:] = 0
        with self.assertRaises(AssertionError):
            audit._check_context(d, source[0], raw[0])
        raw[1]["frozen_internal_metric_weight"][2, 0] *= -1
        with self.assertRaises(AssertionError):
            audit._check_context(d, source[1], raw[1])

    def test_metric_differences_and_feature_blocks(self):
        d, source, _, raw, _, _ = _fixture()
        r = raw[0]
        a = np.array([0.125, 0.75, -0.625, 0.5])
        true = 0.5 * np.tanh(np.tanh(r["h"][:, :1]) * a)
        const = 0.5 * np.tanh(np.tanh(np.sqrt(2)) * a)
        delta = np.stack([abs(true), abs(true - const), abs(2 * true)])
        r["weightDifference"] = np.stack([delta.mean(-1), delta.max(-1)], axis=-1)
        audit._check_context(d, source[0], r)
        r["weightDifference"][1, 6, 1] += 0.2
        with self.assertRaises(AssertionError):
            audit._check_context(d, source[0], r)

    def test_rms_floor_precedes_square_root(self):
        h = np.array([[0.0, 0.0], [4e-7, 0.0]])
        value = audit._coeff(h, np.array([[1.0, 0.0]]), np.array([[1.0]]))
        np.testing.assert_allclose(
            value[:, 0], [1.0, 1 + 0.5 * np.tanh(np.tanh(0.4))], rtol=0, atol=1e-15
        )


if __name__ == "__main__":
    unittest.main()
