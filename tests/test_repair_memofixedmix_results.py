"""Post-score audit of the fixed-context captures and registered comparisons."""

import unittest

import numpy as np
from rtm_prefix_locks import PINS
from test_repair_memofield_results import confirm, get


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def signed(x):
    return (x > 1e-12).astype(int) - (x < -1e-12).astype(int)


def paired(raw):
    # Align the two displays first, then compute the candidate difference.
    aligned = (raw[:, :, ::2].astype(float) + raw[:, :, 1::2, ..., ::-1]) / 2
    margins = aligned[..., 0] - aligned[..., 1]
    return margins.reshape(2, 3, 64, 2, 2, 2, *margins.shape[-2:])


def check_votes(raw, d, prior, x, model):
    endpoints, step, feature = (paired(raw[k]) for k in ("endpoint", "step", "feature"))
    keys = d["testKey"][..., 0, :, :]
    ridge = prior["margins"][model, ..., 8]
    baseline = x["baseMargin"][model]
    for slot in (0, 1):
        old, fresh = endpoints[slot, ..., 0, :], endpoints[slot, ..., 1, :]
        origin = old[..., [0, 0, 0, 0, 0, 0, 1, 2, 5, 5, 6, 6, 7, 0, 8]]
        origin[..., 13] = ridge
        if slot == 0:
            same(origin, baseline)
        other = np.flip(ridge, axis=3 + slot)
        # Index by physical input after the two orders are applied. Equal
        # feature vectors alone do not identify equal observed returns.
        runs = d["runs"][:, [slot, 1 - slot]]
        equal = (runs[..., 1] == runs[..., 2])[None, :, :, None, None, None]
        np.testing.assert_array_equal(
            np.where(equal[0], keys[..., slot, :], 0),
            np.where(equal[0], np.flip(keys, axis=2 + slot)[..., slot, :], 0),
        )
        for w in range(3):

            def blend(a, b, w=w):
                return ((3 - w) * a + (1 + w) * b) / 4

            s, f = step[slot, ..., w, :], feature[slot, ..., w, :]
            line = blend(old, fresh)
            columns = (
                s[..., 0],
                line[..., 0],
                f[..., 0],
                (fresh if w == 2 else old)[..., 0],
                fresh[..., 0],
                old[..., 0],
                s[..., 1],
                s[..., 2],
                f[..., 5],
                line[..., 5],
                f[..., 6],
                line[..., 6],
                old[..., 7],
                blend(ridge, other),
                s[..., 3],
            )
            expected = np.where(equal, baseline, np.stack(columns, -1))
            same(x["flipMargin"][model, ..., slot, w, :], expected)
            np.testing.assert_array_equal(
                x["flip"][model, ..., slot, w, :], signed(expected)
            )


@unittest.skipUnless(
    all(n in PINS for n in range(7993, 7999)), "Awaiting R7998 archives"
)
class FixedMixResults(unittest.TestCase):
    def test_vote_order_and_unchanged_baseline(self):
        d, prior, x = get(7993), get(7984), get(7996)
        np.testing.assert_array_equal(x["weights"], [0.25, 0.5, 0.75])
        np.testing.assert_array_equal(signed(x["baseMargin"]), x["base"])
        columns = [0, 0, 0, 0, 0, 0, 1, 2, 5, 5, 6, 6, 7, 8, 16]
        np.testing.assert_array_equal(x["base"], np.take(prior["vote"], columns, -1))
        for model in (0, 1):
            check_votes(get(7994 + model), d, prior, x, model)

    def test_preservation_and_thresholds(self):
        y = get(7997)
        for key, value in get(7998).items():
            same(y[key], value)
        g = y["groups"]
        self.assertEqual(g.shape, (2, 16, 4, 15))
        same(g.mean((1, 2)), y["summary"])
        switch = y["changed"].mean((1, 2))
        same(switch, y["switch"])
        np.testing.assert_array_equal(switch[:, 0], 0)
        self.assertTrue(np.all(abs(g - g[..., :1]) <= y["changed"] + 1e-12))
        np.testing.assert_array_equal(y["impossible"], switch[:, 1] < 0.005 - 1e-12)

        # Pool over the four recheck rates before the paired field test.
        diff = (g[..., :1] - g[..., 1:]).mean(2)
        same(diff.mean(1), y["gain"])
        for start, end in ((0, 5), (5, 13), (13, 14)):
            confirm(diff[..., start:end], y["adjusted"][:, start:end])
        guard = (g[:, :, -1, 0] - g[:, :, -1, 5]).mean(1)
        same(guard, y["guard"])
        for model in (0, 1):
            off, kl, base, forced = np.moveaxis(get(7994 + model)["control"], -1, 0)
            divergence = kl.sum(-1) / 120
            count = np.count_nonzero(base != forced, axis=-1)
            same(divergence, y["kl"][model])
            same(count / 120, y["tokenChanged"][model])
            safe = not off.any() and divergence.max() <= 0.02 and count.max() <= 6
            self.assertEqual(safe, y["preserved"][model])

            def meets(indices, minimum, model=model):
                return all(
                    diff[model, :, i].mean() >= minimum
                    and y["adjusted"][model, i] <= 0.05
                    for i in indices
                )

            promote = safe and guard[model] >= -0.01 and meets(range(5), 0.005)
            self.assertEqual(promote, y["promote"][model])
            self.assertEqual(
                promote and meets(range(5, 13), 0.02), y["internal"][model]
            )
