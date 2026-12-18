"""R2143. Independently rerun clean and single-corruption streams for repair."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pair as pair
import torch

twin = pair.twin
model = pair.model
LOCK = "6f1088fd926a6a734d0873d66400e4080a6a10271db94e81719ec652c15fa44c"
PATH = pair.PATH.with_name("rtm-autoresearch-2143-repair-inputs.npz")


class Replay(twin.Twin):
    def __init__(self, args, slots, bits):
        super().__init__(args, slots, bits)
        self.total = twin.prior.trace.Total()

    def observe(self, *args):
        self.total.observe(*args)
        super().observe(*args)

    def record(self, *args):
        self.total.record(*args)
        super().record(*args)


def replay(args, slots, bits):
    obs = Replay(args, slots, bits)
    with patch.object(twin.compact, "update", obs.capture):
        pred, _ = twin.compact.compact(
            args, slots, bits, buckets=4, assign=twin.old.partition, trace=obs
        )
    return obs, np.column_stack((obs.total.values[:, :2], pred[1]))


def audit_inputs(x, y):
    diff = np.abs(x - y)
    # Preserve the raw discrepancy. Check the joint instead of dividing by
    # a vanishing non-recovery probability. Neither input is rewritten.
    errors = diff > 1e-9
    remaining = 1 - y[..., 1, 1]
    for a, b in ((0, slice(None)), (1, [0, 1, 2, 3, 4, 5, 7])):
        np.testing.assert_allclose(x[..., a, b], y[..., a, b], rtol=0, atol=1e-9)

    def nonrecovered(v):
        z = v[..., 1, :]
        return (1 - z[..., 1]) * (z[..., 5] - z[..., 6])

    joint = np.abs(nonrecovered(x) - nonrecovered(y))
    assert joint.max() <= 2e-12
    assert not np.any(errors[..., 1, 6] & (remaining > 1e-5))
    return np.array(
        [
            errors.sum(),
            diff.max(),
            joint.max(),
            remaining[errors[..., 1, 6]].max(initial=0.0),
        ]
    )


def prepare():
    assert model.sha(twin.old.PATH) == twin.timeline.SOURCE
    _, (ref, q, _, m, h, p) = pair.load(LOCK)
    with np.load(twin.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    x = np.zeros((384, 8, 2, 2, 8))
    prob = np.zeros((384, 8))
    stats = np.zeros((384, 9, 64, 3))
    for i, (args, slots, bits) in enumerate(twin.timeline.held_rows(saved)):
        for j, t in enumerate(args[3]):
            received = bits.copy()
            received[j] ^= 1
            obs, stats[i, j] = replay(args, slots, received)
            x[i, j] = [obs.x[j], obs.other[j]]
            prob[i, j] = obs.prob[j]
        # Recompute filter from observations, never substitute the archived forecast.
        _, stats[i, 8] = replay(args, slots, bits)
        for j, t in enumerate(args[3]):
            np.testing.assert_array_equal(stats[i, j, :t], stats[i, 8, :t])
        if (i + 1) % 32 == 0:
            print("replayed", i + 1, flush=True)
    # Reference arrays below are validation only.
    audit = audit_inputs(x, ref[:, 0].flip(2).numpy())
    print("input diagnostics", audit, flush=True)
    np.testing.assert_allclose(prob, 1 - q[:, 0].numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        stats[:, 8], np.stack([m[:, 0], h[:, 0], p[:, 0]], axis=-1), atol=1e-12, rtol=0
    )
    return {
        "source": np.array(LOCK),
        "audit": audit,
        "steps": saved["steps"],
        "x": x,
        "q": prob,
        "stats": stats,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
