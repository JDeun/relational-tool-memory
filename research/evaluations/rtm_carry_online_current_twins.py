"""R2139. Branch at each received bit before updating the recovery filter."""

from copy import copy
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_states as prior
import torch

compact = prior.compact
timeline = prior.timeline
exact = timeline.exact
old = timeline.old
model = prior.model
PATH = prior.PATH.with_name("rtm-autoresearch-2139-twins.npz")


class Twin(timeline.Timeline):
    def __init__(self, args, slots, bits):
        super().__init__(len(args[0]), slots, bits)
        self.rows = args[2]
        self.other = np.zeros_like(self.x)
        self.prob = np.zeros(8)

    def capture(self, old, temp, *likelihoods):
        self.pre = old, temp
        return prior.update(old, temp, *likelihoods)

    def observe(self, t, check, fixed, normal, positive):
        if check:
            alt = copy(self)
            for name in ("pool", "mass", "hit", "x", "bits"):
                setattr(alt, name, getattr(self, name).copy())
            alt.bits[self.j] ^= 1
            table, blank, point, _ = self.rows[t]
            obs, base = table.numpy(), blank.numpy()
            choices = [point] + [i for i in exact.tree.trial.trial.POINTS if i != point]
            original = int(alt.bits[self.j]) ^ exact.ERROR
            mask = exact.REPLY[choices[self.slots[self.j]] - 1][original]
            n = mask @ obs.T
            pos = mask[:, 1::2] @ obs[:, 1::2].T
            changed, _, hit = prior.update(
                *self.pre,
                mask @ base.T,
                obs.sum(-1),
                n,
                pos,
                mask[:, 1::2] @ base[:, 1::2].T,
            )
            timeline.Timeline.observe(alt, t, True, fixed, n, pos)
            self.branch = alt, fixed, n, pos, changed, hit, normal
        super().observe(t, check, fixed, normal, positive)

    def record(self, t, wait, old_mass, total, hit):
        if self.check:
            alt, fixed, n, pos, changed, success, normal = self.branch
            # Both waiting and fixed have just been multiplied by normal.
            # Impossible cells have zero likelihood on both branches.
            assert not ((normal == 0) & (n != 0)).any()
            w = compact.ratio(wait, normal)
            f = compact.ratio(fixed, normal)
            den = (w * n).sum() + (f * n).sum() + changed.sum()
            success += ((w + f) * pos).sum()
            assert den > 0 and np.isfinite(den)
            timeline.Timeline.record(alt, t, w * n, changed, den, success)
            self.other[self.j] = alt.x[self.j]
            self.prob[self.j] = den / (total + den)
            del self.branch
        super().record(t, wait, old_mass, total, hit)


def branch(args, slots, bits):
    observer = Twin(args, slots, bits)
    with patch.object(compact, "update", observer.capture):
        pred, _ = compact.compact(
            args, slots, bits, buckets=4, assign=old.partition, trace=observer
        )
    assert observer.j == 8
    return observer, pred


def pack(rows, key):
    with np.load(timeline.PATH) as f:
        x, flips, steps = (f[key + k] for k in ("x", "flips", "steps"))
    other = np.zeros_like(x)
    prob = np.zeros(x.shape[:3])
    for i, ((args, slots, bits), masks) in enumerate(zip(rows, flips, strict=True)):
        for mask in np.unique(masks):
            read = bits ^ old.mix.MASKS[mask]
            obs, pred = branch(args, slots, read)
            idx = np.flatnonzero(masks == mask)[0]
            np.testing.assert_array_equal(obs.x, x[i, idx])
            if i % 32 == 0 and mask == masks[0]:
                for j, t in enumerate(steps[i]):
                    flip = read.copy()
                    flip[j] ^= 1
                    chk, alt = branch(args, slots, flip)
                    np.testing.assert_allclose(
                        obs.other[j], chk.x[j], rtol=0, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        obs.prob[j],
                        1 / (1 + np.exp(pred[0, t] - alt[0, t])),
                        rtol=0,
                        atol=1e-12,
                    )
            other[i, masks == mask] = obs.other
            prob[i, masks == mask] = obs.prob
        if (i + 1) % 32 == 0:
            print(key, "twins", i + 1, flush=True)
    assert np.isfinite(other).all() and 0 < prob.min() <= prob.max() < 1
    assert (other[..., 0, 1] == -x[..., 0, 1]).all()
    for j in range(8):
        bits = flips % (1 << (j + 1))
        for r in range(1, 9):
            same = bits[:, :r] == bits[:, r : r + 1]
            g = np.flatnonzero(same.any(1))
            ref = same[g].argmax(1)
            for a in (other, prob):
                np.testing.assert_array_equal(a[g, r, j], a[g, ref, j])
    return {key + "other": other, key + "q": prob}


def prepare():
    assert model.sha(timeline.PATH) == prior.trace.trial.prior.LOCK
    assert model.sha(old.PATH) == timeline.SOURCE
    with np.load(old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    return {
        "source": np.array(model.sha(timeline.PATH)),
        **pack(timeline.training_rows(), ""),
        **pack(timeline.held_rows(saved), "test_"),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
