"""R2616–2618. Update the unverified error probability of a fixed earlier record."""

from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_hull as hull
import rtm_carry_online_current_verified as verified
import torch

train = hull.train
data = train.data
model = train.model
old = verified.old
mix = verified.mix
PATH = train.PATH.with_name("rtm-autoresearch-2618-posterior.npz")


def current(tree, prior, offset, steps, received):
    # Each prefix uses only the low bits received by the current request.
    counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
    starts = offset + counts.cumsum() - counts
    out = np.zeros((len(received), 4, 64, 3))
    terms = 0
    for t, (n, start) in enumerate(zip(counts, starts, strict=True)):
        if n == 1:
            continue
        ids = np.arange(n)
        log, p = tree[:, start + ids]
        err = (received[:, None] % n) ^ ids
        mass = prior.reshape(-1, n).sum(0)[err] * np.exp(log - log.max())
        for j in range(min(4, int(n).bit_length() - 1)):
            terms += mass.size
            positive = (err & (1 << j)) != 0
            pos = mass * positive
            neg = mass * (~positive)
            a, b = neg.sum(1), pos.sum(1)
            assert a.min() > 0 and b.min() > 0
            out[:, j, t] = np.stack(
                [b / (a + b), (neg @ p) / a, (pos @ p) / b], axis=-1
            )
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1 + 1e-12
    return out, terms


def collect(rows, which, source):
    prior = mix.priors()[-1]
    all_probs = []
    terms = 0
    checks = []
    elapsed = 0.0
    for i, (tree, main, offset, steps, bits, masks) in enumerate(rows):
        start = perf_counter()
        x, n = current(tree, prior, offset, steps, bits ^ masks)
        elapsed += perf_counter() - start
        terms += n
        base, branches = verified.paths(tree, main, offset, steps, bits, masks, prior)
        e, p0, p1 = np.moveaxis(x, -1, 0)
        valid = np.arange(64) >= steps[:4, None]
        observed = (masks[:, None, None] >> np.arange(4)[:, None]) & 1
        j = which[i]
        sel = np.arange(len(masks))[:, None]
        q = e[sel, j]
        initial = q[sel, np.arange(4), steps[:4]]
        np.testing.assert_array_equal(observed[sel, j, 0], source[i, ..., 1, 3])
        checks.append(
            [
                abs(((1 - e) * p0 + e * p1 - base[:, None])[:, valid]).max(),
                abs((np.where(observed, p1, p0) - branches[1, :, :4])[:, valid]).max(),
                abs(initial - source[i, ..., 1, 2]).max(),
            ]
        )
        assert max(checks[-1]) < 1e-11
        available = np.arange(64) >= steps[:4, None]
        all_probs.append(np.where(available, q, 0))
    print(len(all_probs), "histories", elapsed, "seconds", terms, "terms", flush=True)
    return np.stack(all_probs), np.max(checks, axis=0), terms


def training(steps, flips):
    prior = mix.priors()[-1]
    for i, ((args, slots, bits), mask) in enumerate(
        zip(verified.inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        tree = mix.tree.tree(args, slots)
        main = mix.integrate(tree, steps[i, None], prior[None])[0]
        yield tree, main, 0, steps[i], int(bits @ (1 << np.arange(8))), mask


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
                b[0].swapaxes(2, 3), steps, flips
            )
            assert count > 0 and err < 1e-11
    assert a[0].shape == (128, 9, 4, 64) and b[0].shape == (384, 9, 4, 64)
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
