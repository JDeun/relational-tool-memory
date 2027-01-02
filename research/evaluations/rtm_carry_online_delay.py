"""R2119. Trace all recovered hypotheses even after the eighth check."""

import numpy as np
import rtm_carry_online_envelope as trial
import torch

timeline = trial.model.inputs
old = timeline.old
PATH = old.PATH.with_name("rtm-autoresearch-2119-total.npz")


class Total:
    def __init__(self):
        self.values = np.zeros((64, 6))

    def observe(self, t, check, fixed, normal, positive):
        self.values[t, :2] = (fixed * normal).sum(), (fixed * positive).sum()

    def record(self, t, wait, old_mass, total, hit):
        self.values[t, 2:] = [
            wait.sum(),
            *old_mass.sum((0, 2, 3)),
            old_mass[:, :, -4:].sum(),
        ]
        self.values[t] /= total

    def recover(self, returning):
        pass


def validate(values, prefix="test_"):
    with np.load(timeline.PATH) as f:
        t, p, m, h = (f[prefix + k] for k in ("steps", "keep", "mass", "hit"))
    before = np.arange(64) <= t[:, None, -1:]
    assert values.shape == (*p.shape, 6)
    assert np.isfinite(values).all() and values.min() >= 0
    mass, hit = values[..., 0], values[..., 1]
    assert (hit <= p + 1e-12).all() and (mass - hit <= 1 - p + 1e-12).all()
    assert (hit <= mass + 1e-12).all()
    np.testing.assert_allclose(mass + values[..., 2:5].sum(-1), 1, atol=1e-12, rtol=0)
    for a, b in [(mass, m), (hit, h)]:
        d = a - b.sum(-1)
        assert d.min() >= -1e-12 and np.max(np.abs(d * before)) <= 1e-12


def pack(rows, prefix="test_"):
    with np.load(timeline.PATH) as f:
        flips, p = f[prefix + "flips"], f[prefix + "keep"]
    values = np.zeros((*p.shape, 6))
    for i, ((args, slots, bits), masks) in enumerate(zip(rows, flips, strict=True)):
        for mask in np.unique(masks):
            obs = Total()
            read = bits ^ old.mix.MASKS[mask]
            pred, _ = old.compact(
                args, slots, read, buckets=4, assign=old.partition, trace=obs
            )
            np.testing.assert_allclose(
                pred[1], p[i, np.flatnonzero(masks == mask)[0]], rtol=0, atol=1e-12
            )
            values[i, masks == mask] = obs.values
        if (i + 1) % 64 == 0:
            print("histories", i + 1, flush=True)
    validate(values, prefix)
    return values


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert timeline.sha(old.PATH) == timeline.SOURCE
    with np.load(old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    trial.model.save(
        PATH,
        {
            "source": np.array(timeline.sha(timeline.PATH)),
            "values": pack(timeline.held_rows(saved)),
        },
    )
