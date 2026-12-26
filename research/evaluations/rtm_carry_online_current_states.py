"""R2132. Decompose the compact posterior into waiting, change, fault, recovery."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_compact as compact
import rtm_carry_online_current_prefix as prefix
import torch

trial = prefix.trial
inputs = trial.inputs
trace = inputs.train.trace
timeline = trace.timeline
model = trial.model
PATH = trial.PATH.with_name("rtm-autoresearch-2132-states.npz")
update = compact.update


class States:
    def __init__(self):
        self.values = np.zeros((64, 4, 2))

    def inspect_update(self, old, temp, alt, sensor, normal, positive, altpos):
        # For a real change, the old rule has a unit observation likelihood.
        self.changed = (temp[:, 0] * positive[:, None]).sum()
        # For a fault, the temporary rule carries the sensor evidence.
        mass = old[:, 1].sum(-1)
        observed = (temp[:, 1] * sensor).sum(-1)
        self.broken = (
            (old[:, 1] * altpos[:, None]).sum(-1) * compact.ratio(observed, mass)
        ).sum()
        return update(old, temp, alt, sensor, normal, positive, altpos)

    def observe(self, t, check, fixed, normal, positive):
        self.normal = normal
        self.positive = positive
        self.fixed = (fixed * normal).sum()
        self.restored = (fixed * positive).sum()

    def record(self, t, wait, old_mass, total, hit):
        rate = compact.ratio(self.positive, self.normal)
        self.values[t, :, 0] = [wait.sum(), *old_mass.sum((0, 2, 3)), self.fixed]
        self.values[t, :, 1] = [
            (wait * rate).sum(),
            self.changed,
            self.broken,
            self.restored,
        ]
        self.values[t] /= total

    def recover(self, returning):
        pass


def validate(states, ref, keep, steps, flips):
    assert states.shape == (*keep.shape, 4, 2)
    assert np.isfinite(states).all() and states.min() >= 0
    m, h = states[..., 0], states[..., 1]
    assert (h <= m + 1e-12).all()
    for a, b in [
        (m.sum(-1), 1.0),
        (h.sum(-1), keep),
        (m, ref[..., [2, 3, 4, 0]]),
        (h[..., 3], ref[..., 1]),
    ]:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    count, err = prefix.audit(states, steps, flips)
    assert count > 0 and err <= 1e-12


def pack(rows, key, ref):
    with np.load(timeline.PATH) as f:
        flips, keep, steps = (f[key + k] for k in ("flips", "keep", "steps"))
    result = np.zeros((*keep.shape, 4, 2))
    obs = States()
    # Scope instrumentation to this single-threaded replay, preserving R2080.
    with patch.object(compact, "update", obs.inspect_update):
        for i, ((args, slots, bits), masks) in enumerate(zip(rows, flips, strict=True)):
            for mask in np.unique(masks):
                read = bits ^ trace.old.mix.MASKS[mask]
                pred, _ = compact.compact(
                    args, slots, read, buckets=4, assign=trace.old.partition, trace=obs
                )
                np.testing.assert_allclose(
                    pred[1],
                    keep[i, np.flatnonzero(masks == mask)[0]],
                    rtol=0,
                    atol=1e-12,
                )
                result[i, masks == mask] = obs.values
            if (i + 1) % 64 == 0:
                print("states", i + 1, flush=True)
    validate(result, ref, keep, steps, flips)
    return result


def prepare():
    assert model.sha(timeline.PATH) == trace.trial.prior.LOCK
    assert model.sha(inputs.train.PATH) == trial.TRAIN
    assert model.sha(trace.PATH) == inputs.HELD
    assert model.sha(trace.old.PATH) == timeline.SOURCE
    with np.load(trace.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    doc = {"source": np.array([trial.TRAIN, inputs.HELD])}
    with np.load(inputs.train.PATH) as f:
        doc["train"] = pack(timeline.training_rows(), "", f["values"])
    with np.load(trace.PATH) as f:
        doc["held"] = pack(timeline.held_rows(saved), "test_", f["values"])
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
