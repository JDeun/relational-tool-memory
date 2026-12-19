"""R2628–2630. Agree on the verified fact and vary only propagation to other records."""

from time import perf_counter

import numpy as np
import rtm_carry_delivery_channel as channel
import rtm_carry_delivery_propagation as propagation
import rtm_carry_online_current_pool_posterior as post
import torch

hull = post.hull
train = post.train
data = post.data
model = post.model
old = post.old
mix = post.mix
verified = post.verified
training = post.training
PATH = train.PATH.with_name("rtm-autoresearch-2630-propagate.npz")


def priors():
    joint, local = propagation.channels(mix.priors()[-1])
    laws = np.stack([local, channel.intermediate(), joint])
    ok = mix.MASKS.T[:, None, :] == np.arange(2)[None, :, None]
    assert not laws[:, ~ok].any()
    np.testing.assert_allclose(laws.sum(-1), 1.0, rtol=0, atol=1e-13)
    return laws[:, :4]


def forecasts(tree, laws, offset, steps, received, which, wrong, base):
    assert (which >= 0).all() and (which <= np.arange(4)).all()
    assert np.isin(wrong, [0, 1]).all()
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    starts = offset + counts.cumsum() - counts
    out = np.broadcast_to(base[:, None, :, None], (*which.shape, 64, 3)).copy()
    terms = 0
    for seen in range(1, 9):
        k = 2**seen
        ids = np.arange(k)
        at = np.flatnonzero(counts == k)
        log, p = tree[:, starts[at] + ids[:, None]]
        mass = np.exp(log - log.max(0))
        err = (received[:, None] % k) ^ ids
        prefix = laws.reshape(3, 4, 2, -1, k).sum(-2)
        for j in range(min(seen, 4)):
            now = at[at >= steps[j] + 2]
            if not len(now):
                continue
            slot = which[:, j]
            w = prefix[:, slot, wrong[:, j]]
            w = np.take_along_axis(w, err[None], axis=-1)
            assert not np.any(w * ((err >> slot[:, None]) & 1 != wrong[:, j, None]))
            index = now - at[0]
            den = w @ mass[:, index]
            assert den.min() > 0
            out[:, j, now] = np.moveaxis(
                (w @ (mass[:, index] * p[:, index])) / den, 0, -1
            )
            terms += w.size * len(now)
    assert out.min() >= 0 and out.max() <= 1 + 1e-12
    return out, terms


def collect(rows, which, source):
    laws = priors()
    prior = mix.priors()[-1]
    forecasts_all = []
    terms = 0
    checks = []
    elapsed = 0.0
    for i, (tree, main, offset, steps, bits, masks) in enumerate(rows):
        b, branches = verified.paths(tree, main, offset, steps, bits, masks, prior)
        wrong = source[i, ..., 1, 3].astype(int)
        j = which[i]
        np.testing.assert_array_equal(wrong, (masks[:, None] >> j) & 1)
        start = perf_counter()
        q, n = forecasts(tree, laws, offset, steps, bits ^ masks, j, wrong, b)
        elapsed += perf_counter() - start
        terms += n
        after = np.arange(64) >= steps[:4, None] + 2
        ref = np.where(
            after, branches[1, np.arange(len(masks))[:, None], j], b[:, None]
        )
        gap = float(abs(q[..., 2] - ref).max())
        assert gap < 1e-11
        np.testing.assert_array_equal(
            q[:, ~after], np.broadcast_to(b[:, None, :, None], q.shape)[:, ~after]
        )
        checks.append(gap)
        forecasts_all.append(q)
    print(
        len(forecasts_all), "histories", elapsed, "seconds", terms, "terms", flush=True
    )
    return np.stack(forecasts_all), max(checks), terms


def prepare():
    assert model.sha(data.PATH) == train.old.SOURCE
    assert model.sha(data.rank.PATH) == data.score.TRAIN
    assert model.sha(old.PATH) == verified.inputs.timeline.SOURCE
    assert model.sha(mix.PATH) == old.LOCK and model.sha(mix.tree.PATH) == mix.LOCK
    with np.load(data.PATH) as src, np.load(data.rank.PATH) as r:
        a = collect(training(r["steps"], r["flips"]), src["j"], src["x"])
        with (
            np.load(old.PATH) as f,
            np.load(mix.PATH) as g,
            np.load(mix.tree.PATH) as h,
        ):
            old.verify(f)
            steps, flips, bits = f["steps"], f["flips"], f["original"]
            tree, offsets = h["tree"], h["offsets"]
            main = g["predictions"][-1]
            np.testing.assert_array_equal(offsets, g["offsets"])
            assert offsets[0] == 0 and offsets[-1] == tree.shape[1] == len(main)
            assert (np.diff(offsets) > 0).all()
            rows = (
                (tree, main, o, s, b, m)
                for o, s, b, m in zip(offsets[:-1], steps, bits, flips, strict=True)
            )
            b = collect(rows, src["test_j"], src["test_x"])
            count, err = hull.score.trial.prefix.audit(
                b[0].swapaxes(2, 3).reshape(384, 9, 64, 12), steps, flips
            )
            assert count > 0 and err < 1e-11
    assert a[0].shape == (128, 9, 4, 64, 3) and b[0].shape == (384, 9, 4, 64, 3)
    return {
        "train": a[0],
        "dev": b[0],
        "checks": np.stack([a[1], b[1]]),
        "terms": np.array([a[2], b[2]]),
        "prefixes": count,
        "error": err,
        "source": np.array(train.old.SOURCE),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
