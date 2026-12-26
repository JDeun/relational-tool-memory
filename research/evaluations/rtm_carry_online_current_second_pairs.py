"""R3195–3198. Simultaneous decisions with a single second review per pair."""

import numpy as np
import rtm_carry_online_current_second_refit as study

rep = study.rep
W = study.trial.score.W
SEEDS = (320201, 320202)
BASE = ("random", "error", "variance", "blind")
KINDS = study.model.KINDS[:-1]
NAMES = (*BASE, *KINDS)


def order(n):
    rng = np.random.default_rng(319500 + n)
    ids = np.concatenate([rng.permutation(32) + 32 * i for i in range(8)])
    np.testing.assert_array_equal(np.sort(ids), np.arange(256))
    np.testing.assert_array_equal(ids // 32, np.arange(256) // 32)
    return ids


def allocate(values):
    # Order contains consecutive, disjoint pairs. Rows index independent paths.
    left = values[..., ::2, :, None]
    right = values[..., 1::2, None, :]
    win = (left > right).astype(float) + 0.5 * (left == right)
    marginal = np.empty_like(values, dtype=float)
    marginal[..., ::2, :] = win @ W
    marginal[..., 1::2, :] = (1 - win).swapaxes(-1, -2) @ W
    expected = marginal @ W
    np.testing.assert_allclose(
        expected[..., ::2] + expected[..., 1::2], 1, rtol=0, atol=1e-14
    )
    return marginal, win


def priorities(g, blind, raw):
    # Only record six is eligible here. Its current posterior includes the first reply.
    v = g[..., 3]
    log = np.log(v + 1e-8)
    values = [np.zeros_like(v), g[..., 0], v, blind[..., 3]]
    for k in KINDS:
        values.append(log + 2 * np.tanh(raw[k]))
    assert not raw["relationOff"].any()
    value = np.stack(values)
    assert np.isfinite(value).all()
    return value


def evaluate(batch, ids, raw):
    doc, steps, _, _, first, one, y, masks = batch
    assert (first < 4).all()
    gains = {}
    marginals = []
    differences = []
    for t, s in enumerate(study.trial.SCHEDULES):
        g = doc["grid"][t, :, :, 5]
        blind = doc["blind"][t, :, :, 5]
        v = priorities(g, blind, {k: raw[k][t] for k in (*KINDS, "relationOff")})
        m, w = allocate(v[:, ids])
        _, off = allocate(np.log(g[ids, :, 3] + 1e-8))
        np.testing.assert_array_equal(off, w[NAMES.index("variance")])
        np.testing.assert_array_equal(m[0], np.full((256, 9), 0.5))
        # Marginalize losses, not probability forecasts.
        last = doc["pairs"][t, :, :, 5]
        diff = (one[t] - y[:, None]) ** 2 - (last - y[:, None]) ** 2
        assert not np.where(np.arange(64) < steps[:, 5, None, None] + 2, diff, 0).any()
        gains[s] = np.einsum("khp,hpr,p->khr", m, diff[ids], W)
        np.testing.assert_allclose(
            gains[s][0],
            0.5 * np.average(diff[ids], axis=1, weights=W),
            rtol=0,
            atol=1e-15,
        )
        marginals.append(m)
        d = abs(w - w[NAMES.index("internal")])
        differences.append(np.einsum("khab,a,b->kh", d, W, W))
    return (
        gains,
        {k: m[ids] for k, m in masks.items()},
        np.stack(marginals),
        np.stack(differences),
    )


def bootstrap(effects, seed):
    assert effects.shape[:2] == (5, 128)
    pairs = effects.reshape(5, 64, 2, -1).mean(2)
    rng = np.random.default_rng(seed)
    boot = np.zeros((rep.DRAWS, effects.shape[-1]))
    for rows in pairs:
        sample = rng.multinomial(16, np.full(16, 1 / 16), (rep.DRAWS, 4))
        boot += sample.reshape(rep.DRAWS, 64) @ rows
    return pairs.mean((0, 1)), boot / 320
