"""R2369–2371. Which check could identify the rule we may need to restore?"""

import numpy as np
import rtm_carry_online_current_alarm_direction as direction
import torch

info, fit = direction.info, direction.fit
timeline = info.timeline
PATH = info.PATH.with_name("rtm-autoresearch-2371-old-rule.npz")


class Original(info.Joint):
    def record(self, t, wait, old_mass, total, hit):
        super().record(t, wait, old_mass, total, hit)
        if self.check:
            active = old_mass.sum(2) / total
            state = np.stack(
                [wait / total, active[:, 0], active[:, 1], self.pool.sum(1)], 1
            )
            joint = np.stack([state[timeline.exact.ERROR == e].sum(0) for e in (0, 1)])
            np.testing.assert_allclose(
                joint.sum(-1), self.joint[-1], atol=1e-12, rtol=0
            )
            self.joint[-1] = joint


def contribution(joint):
    assert (
        joint.shape[-3:-1] == (2, 4) and joint.min() >= 0 and np.isfinite(joint).all()
    )
    mass = joint.sum((-1, -2), keepdims=True)
    np.testing.assert_allclose(mass.sum(-3), 1, atol=1e-12, rtol=0)
    q = np.divide(joint, mass, out=np.zeros_like(joint), where=mass > 0)
    d = np.sqrt(mass.prod(-3)) * (q[..., 1, :, :] - q[..., 0, :, :])
    delta = d.sum(-2, keepdims=True)
    u = (d * delta).sum(-1)
    value = (delta**2).sum((-2, -1))
    p = joint.sum((-2, -3))
    cond = q.sum(-2)
    before = (p * (1 - p)).sum(-1)
    after = (mass[..., 0, 0] * (cond * (1 - cond)).sum(-1)).sum(-1)
    err = np.array([abs(value - (before - after)).max(), abs(value - u.sum(-1)).max()])
    assert err.max() < 1e-12 and value.max() <= 0.5 + 1e-12
    return u, value, err


def magnitude(u):
    return abs(u - u.mean(-1, keepdims=True)).sum(-1)


def weights(u, tau):
    scaled = u - u.mean(-1, keepdims=True)
    denom = magnitude(u)[..., None] + tau
    return np.divide(scaled, denom, out=np.zeros_like(u), where=denom > 0)


def indices(flips):
    _, first, idx = np.unique(
        (8 * np.arange(len(flips))[:, None] + flips % 8).ravel(),
        return_index=True,
        return_inverse=True,
    )
    return first, idx.reshape(flips.shape)


def check(a, flips, ref):
    for t in range(3):
        keys = (8 * np.arange(len(flips))[:, None] + flips % (2 ** (t + 1))).ravel()
        _, first, idx = np.unique(keys, return_index=True, return_inverse=True)
        v = a[:, :, t].reshape(len(keys), -1)
        np.testing.assert_allclose(v, v[first][idx.ravel()], atol=1e-12, rtol=0)
    err = abs(a.sum(-1) - ref).max()
    assert err < 1e-10
    return err


def prepare():
    direction.value.load(direction.SOURCE)
    with np.load(timeline.old.PATH) as f:
        saved = {k: f[k] for k in ("slots", "steps")}
    result = {"source": np.array(direction.SOURCE)}
    with np.load(timeline.PATH) as f, np.load(info.PATH) as ref:
        for k, rows in (
            ("", timeline.training_rows()),
            ("test_", timeline.held_rows(saved)),
        ):
            flips = f[k + "flips"]
            a, checks = info.build(rows, flips, tracker=Original)
            print(k, a.shape, flush=True)
            first, idx = indices(flips)
            raw = a.reshape(-1, *a.shape[2:])[first]
            np.testing.assert_array_equal(raw[idx], a)
            result[k + "joint"] = raw
            result[k + "checks"] = checks
            result[k + "marginal"] = np.array(check(a, flips, ref[k + "joint"]))
            u, v, err = contribution(a)
            result[k + "u"] = u
            result[k + "total"] = v
            result[k + "errors"] = err
            print(k, max(checks), result[k + "marginal"], err, flush=True)
    result["tau"] = np.array(info.quantile(magnitude(result["u"]), 0.5))
    result["cut"] = np.array(info.quantile(result["total"], 0.85))
    print(result["tau"], result["cut"])
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit.model.save(PATH, prepare())
