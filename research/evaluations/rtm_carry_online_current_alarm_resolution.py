"""R2342–2343. Prospectively estimate the cause information in verifying one bit."""

import numpy as np
import rtm_carry_online_current_alarm_causes as fit
import rtm_carry_online_timeline as timeline
import torch

PATH = fit.PATH.with_name("rtm-autoresearch-2343-resolution.npz")
SOURCE = "c64886fd320d1a567aa39e1063958a42f500dd70d5402f29f3a98d460298e35f"
W = fit.test.W


class Joint(timeline.Timeline):
    def __init__(self, n, slots, bits):
        super().__init__(n, slots, bits)
        self.joint = []

    def record(self, t, wait, old_mass, total, hit):
        super().record(t, wait, old_mass, total, hit)
        if self.check:
            a = old_mass.sum((2, 3)) / total
            state = np.column_stack([wait.sum(-1) / total, a, self.pool.sum((1, 2))])
            self.joint.append(
                np.stack([state[timeline.exact.ERROR == e].sum(0) for e in (0, 1)])
            )


def prefix(args, slots, received, verified=None, *, tracker=Joint):
    # The reader only sees the first len(received) replies and their observations.
    first, rule, rows, steps, hazards = args
    n = len(received)
    end = int(steps[n - 1]) + 1
    trace = tracker(len(first), slots[:n], received)
    timeline.old.compact(
        (first, rule, rows[:end], steps[:n], hazards[: end - 1]),
        slots[:n],
        received,
        verified,
        buckets=4,
        assign=timeline.old.partition,
        trace=trace,
    )
    assert trace.j == n
    return np.stack(trace.joint)


def value(joint):
    assert joint.shape[-2:] == (2, 4) and np.isfinite(joint).all() and joint.min() >= 0
    mass = joint.sum(-1, keepdims=True)
    np.testing.assert_allclose(mass.sum(-2), 1, atol=1e-12, rtol=0)
    conditional = np.divide(joint, mass, out=np.zeros_like(joint), where=mass > 0)
    prior = joint.sum(-2)
    v = mass.prod(-2) * (conditional[..., 0, :] - conditional[..., 1, :]) ** 2
    diff = prior * (1 - prior) - (mass * conditional * (1 - conditional)).sum(-2)
    np.testing.assert_allclose(v, diff, rtol=0, atol=1e-12)
    assert (v.sum(-1) <= 0.5 + 1e-12).all()
    return v


def quantile(v, p):
    assert v.shape == (128, 9, 3) and 0 < p < 1
    w = np.broadcast_to(W[None, :, None], v.shape).ravel()
    idx = np.argsort(v.ravel())
    return float(v.ravel()[idx[np.searchsorted(w[idx].cumsum(), p * w.sum())]])


def weights(v, tau):
    den = v.sum(-1, keepdims=True) + tau
    return np.divide(v, den, out=np.zeros_like(v), where=den > 0)


def verify(joint, x, flips):
    probs = fit.masses(torch.from_numpy(x)).numpy()
    errors = [
        abs(probs - joint.sum(-2)).max(),
        abs(x[..., 0, 5] - joint[..., 1, :].sum(-1)).max(),
    ]
    assert max(errors) < 1e-10
    for j in range(3):
        ids = flips % (2 ** (j + 1))
        for r in range(1, 9):
            same = ids[:, :r] == ids[:, r : r + 1]
            ix = np.flatnonzero(same.any(1))
            first = same[ix].argmax(1)
            np.testing.assert_allclose(
                joint[ix, r, j], joint[ix, first, j], rtol=0, atol=1e-12
            )
    return np.array(errors)


def build(rows, flips, *, tracker=Joint):
    out = None
    checks = []
    for i, ((args, slots, bits), masks) in enumerate(zip(rows, flips, strict=True)):
        seen = masks % 8
        for mask in np.unique(seen):
            received = bits[:3] ^ timeline.old.mix.MASKS[mask, :3]
            joint = prefix(args, slots, received, tracker=tracker)
            if out is None:
                out = np.empty((*flips.shape, *joint.shape))
            out[i, seen == mask] = joint
            if i % 32 == 0 and mask == seen[0]:
                for j in range(3):
                    for e in (0, 1):
                        # Try each possible original, never look up which one was delivered incorrectly.
                        known = (j, int(received[j]) ^ e)
                        actual = prefix(
                            args, slots, received[: j + 1], known, tracker=tracker
                        )[-1]
                        expected = joint[j, e] / joint[j, e].sum()
                        checks.append(abs(actual.sum(0) - expected).max())
                        assert not actual[1 - e].any()
        if (i + 1) % 64 == 0:
            print(len(flips), i + 1, flush=True)
    assert len(checks) == len(flips) // 32 * 6 and max(checks) < 1e-9
    return out, np.array(checks)


def prepare():
    assert (
        timeline.sha(timeline.PATH) == SOURCE
        and timeline.sha(timeline.old.PATH) == timeline.SOURCE
    )
    utility = fit.data.anchor.reward
    assert fit.model.sha(utility.data.PATH) == utility.SOURCE
    with np.load(timeline.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    result = {"source": np.array(SOURCE), "features": np.array(utility.SOURCE)}
    with np.load(timeline.PATH) as f, np.load(utility.data.PATH) as g:
        for key, rows in (
            ("", timeline.training_rows()),
            ("test_", timeline.held_rows(saved)),
        ):
            flips = f[key + "flips"]
            joint, checks = build(rows, flips)
            result[key + "checks"] = checks
            result[key + "marginals"] = verify(
                joint, g[key + "x"][..., :3, :, :], flips
            )
            result[key + "joint"] = joint
            result[key + "value"] = value(joint)
    total = result["value"].sum(-1)
    result["tau"] = np.array(quantile(total, 0.5))
    result["cut"] = np.array(quantile(total, 0.85))
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit.model.save(PATH, prepare())
