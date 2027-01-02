"""R2817–2820. Isolate what the newest bit says about return from a temporary rule."""

import sys

import numpy as np
import rtm_carry_online_current_pool_regime_paths as tree
import rtm_carry_online_current_pool_reversion_fit as fit
import torch

prior = tree.prior
model = tree.model
PATH = fit.PATH.with_name("rtm-autoresearch-2820-evidence.npz")
COLUMNS = ("received", "opposite", "masked", "pReceived")


def branches(raw, steps, bits, flips, which, law, length):
    """Only the received prefix and the verified earlier bit are known to the reader."""
    d = len(flips)
    m = which.shape[1]
    counts = 2 ** np.searchsorted(steps, np.arange(length), side="right")
    assert (which >= 0).all() and (which <= np.arange(m)).all()
    assert raw.shape[1] == counts.sum() and law.shape == (2 ** len(steps),)
    start = counts.cumsum() - counts
    out = np.zeros((d, m, length, 4))
    max_error = 0.0
    for i, t in enumerate(steps):
        available = np.flatnonzero(steps[:m] + 2 <= t)
        if not len(available):
            continue
        bit = 1 << i
        n = 2 * bit
        rows, stops = np.indices((d, len(available)))
        stops = available[stops.ravel()]
        rows = rows.ravel()
        anchor = which[rows, stops]
        assert np.all(anchor < i)
        ids = np.arange(n)
        block = raw[:, start[t] + ids]
        likelihood = np.exp(block[0] - block[0].max())
        # Marginalize unobserved delivery errors after t.
        pmf = law.reshape(-1, n).sum(0)
        actual = (bits ^ flips[rows]) % n
        mismatch = actual[:, None] ^ ids
        verified = ((ids ^ (bits % n)) & (1 << anchor[:, None])) == 0
        shared = likelihood * verified
        joint = shared * pmf[mismatch]
        alt = shared * pmf[mismatch ^ bit]
        # Independent calculation: ignore today's delivered bit from the start.
        hidden = shared * law.reshape(-1, bit).sum(0)[mismatch % bit]
        assert np.allclose(joint + alt, hidden, rtol=1e-12, atol=1e-15)
        g = block[2 + anchor]
        den = np.stack([v.sum(-1) for v in (joint, alt, hidden)], -1)
        assert den.min() > 0
        p, q, h = (
            np.sum(v * g, axis=-1) / den[:, j]
            for j, v in enumerate((joint, alt, hidden))
        )
        w = den[:, 0] / den[:, 2]
        max_error = max(max_error, float(abs(w * p + (1 - w) * q - h).max()))
        out[rows, stops, t] = np.stack([p, q, h, w], -1)
    assert max_error < 1e-11 and np.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1 + 1e-11
    return out, max_error


def compute(rows, steps, flips, which, expected):
    law = tree.mix.priors()[-1]
    values = []
    errors = []
    for i, (args, slots, bits) in enumerate(rows):
        np.testing.assert_array_equal(args[3], steps[i])
        raw = tree.tree(args, slots)
        original = int(bits @ (1 << np.arange(8)))
        v, e = branches(raw, steps[i], original, flips[i], which[i], law, 64)
        mask = (np.arange(64)[None, :] == steps[i, :, None]).any(0)
        allowed = mask & (np.arange(64)[None, :] >= steps[i, :4, None] + 2)
        np.testing.assert_array_equal(
            v[..., 3] > 0, np.broadcast_to(allowed, v.shape[:-1])
        )
        gap = float(abs(v[..., 0] - expected[i] * allowed).max())
        assert gap < 1e-11
        values.append(v)
        errors.append((gap, e))
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    a = np.stack(values)
    assert a.shape == (len(steps), 9, 4, 64, 4)
    count, err = prior.hull.score.trial.prefix.audit(a.swapaxes(2, 3), steps, flips)
    assert count > 0 and err < 1e-10
    return a, np.array([*np.max(errors, axis=0), count, err])


def prepare(training=False):
    timeline = prior.verified.inputs.timeline
    assert model.sha(prior.data.PATH) == prior.train.old.SOURCE
    assert model.sha(prior.data.rank.PATH) == prior.data.score.TRAIN
    assert model.sha(prior.old.PATH) == timeline.SOURCE
    split, lock = ("train", fit.TRAIN) if training else ("dev", fit.DEV)
    assert model.sha(tree.PATHS[split]) == lock
    with (
        np.load(prior.data.PATH) as f,
        np.load(prior.data.rank.PATH if training else prior.old.PATH) as d,
        np.load(tree.PATHS[split]) as r,
    ):
        rows = (
            timeline.training_rows()
            if training
            else timeline.held_rows({k: d[k] for k in ("steps", "slots")})
        )
        a, errors = compute(
            rows,
            d["steps"],
            d["flips"],
            f["j" if training else "test_j"],
            r["stats"][..., 0, 2],
        )
    return {
        "evidence": a,
        "checks": errors,
        "columns": np.array(COLUMNS),
        "source": np.array(lock),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert len(sys.argv) == 1 and not PATH.exists()
    model.save(PATH, prepare())
