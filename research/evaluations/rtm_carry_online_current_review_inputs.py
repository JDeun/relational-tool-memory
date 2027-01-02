"""R2147. Cache observable prefixes and single-record repairs for delayed review."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_preserved as stable
import torch

twin = stable.twin
model = stable.model
timeline = twin.timeline
old = twin.old
pair = stable.replay.pair
PATH = pair.PATH.with_name("rtm-autoresearch-2147-review-inputs.npz")


class Record(stable.Preserved):
    def __init__(self, args, slots, bits):
        super().__init__(args, slots, bits)
        self.stats = twin.prior.trace.Total()

    def observe(self, *args):
        self.stats.observe(*args)
        super().observe(*args)

    def record(self, *args):
        self.stats.record(*args)
        super().record(*args)


def trace(args, slots, read):
    obs = Record(args, slots, read)
    with patch.object(twin.compact, "update", obs.capture):
        pred, _ = twin.compact.compact(
            args, slots, read, buckets=4, assign=old.partition, trace=obs
        )
    assert obs.j == 8
    return (
        np.stack((obs.x, obs.other), axis=1),
        obs.prob,
        np.column_stack((obs.stats.values[:, :2], pred[1])),
    )


def keys(masks, repairs):
    ids = set(map(int, masks))
    if repairs:
        ids.update(int(m) & ~(1 << j) for m in masks for j in range(8))
    return sorted(ids)


def pack(rows, key):
    with np.load(timeline.PATH) as f:
        x, flips, steps, keep = (f[key + k] for k in ("x", "flips", "steps", "keep"))
    records = []
    index = np.zeros((*flips.shape, 9), dtype=int)
    for i, ((args, slots, bits), masks) in enumerate(zip(rows, flips, strict=True)):
        ref = {}
        for mask in keys(masks, bool(key)):
            ref[mask] = len(records)
            v = trace(args, slots, bits ^ old.mix.MASKS[mask])
            records.append(v)
            if mask in masks:
                j = np.flatnonzero(masks == mask)[0]
                np.testing.assert_array_equal(v[0][:, 0], x[i, j])
                np.testing.assert_allclose(v[2][:, 2], keep[i, j], rtol=0, atol=1e-12)
        for j, m in enumerate(masks):
            index[i, j, 0] = ref[int(m)]
            if key:
                index[i, j, 1:] = [ref[int(m) & ~(1 << k)] for k in range(8)]
        if (i + 1) % 32 == 0:
            print(key, "paths", i + 1, len(records), flush=True)
    a, q, s = map(np.stack, zip(*records, strict=True))
    assert np.isfinite(a).all() and (a[:, :, 0, 0, 1] == -a[:, :, 1, 0, 1]).all()
    assert 0 < q.min() <= q.max() < 1
    assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1 + 1e-12
    assert (s[..., 1] <= s[..., 0] + 1e-12).all() and (
        s[..., 1] <= s[..., 2] + 1e-12
    ).all()
    return {
        key + "x": a,
        key + "q": q,
        key + "stats": s,
        key + "idx": index if key else index[:, :, :1],
        key + "steps": steps,
        key + "flips": flips,
    }


def prepare():
    assert model.sha(timeline.PATH) == twin.prior.trace.trial.prior.LOCK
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
