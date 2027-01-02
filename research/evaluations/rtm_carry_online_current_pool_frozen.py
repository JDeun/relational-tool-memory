"""R2547. Freeze all 18 predictions and time-dependent weights before outcomes."""

import sys

import numpy as np
import rtm_carry_online_current_pool_read as read
import rtm_carry_online_current_pool_transfer as transfer
import rtm_carry_online_current_trust_frozen as earlier
import rtm_carry_online_current_trust_pooling_score as pooling
import torch

source = read.source
data = source.source
model = read.model
audit = pooling.score.trial.prefix
PATH = source.PATH.with_name("rtm-autoresearch-2547-pool-frozen.npz")
LOCK = "9f0018254b13663c2e415442c90cab2f70c6f167be7f090a5fe71a191b59d730"
SCHEDULES = earlier.SCHEDULES
BACKBONES = {
    k: PATH.with_name(f"rtm-autoresearch-{n}.npz") for k, n in transfer.FILES.items()
}
CANDIDATES = ("internal", *BACKBONES)
CONTROLS = (
    "group",
    "relationOff",
    "direct",
    "mlp6",
    "mlp64",
    "mixed",
    "permuted",
    "raw",
    "full",
    "none",
)
NAMES = (*CONTROLS, *(name for k in CANDIDATES for name in (k, k + "-fast")))


def checked(path, x, lock, key=None):
    assert model.sha(path) == lock
    with np.load(path) as f:
        assert str(f["input"]) == model.sha(source.PATH)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert abs(f["checks"]).max() < 1e-8 and f["checks"].shape == (6,)
        assert f["setup"] > 0 and (f["seconds"] > 0).all()
        names = tuple(f["names"])
        raw = f["scores"]
        assert raw.shape == (len(names), 256, 9, 4, 4) and np.isfinite(raw).all()
        _, ix, inv = np.unique(
            x.reshape(-1, 2, 8), axis=0, return_index=True, return_inverse=True
        )
        assert int(f["unique"]) == len(ix)
        flat = raw.reshape(len(names), -1, 4)
        np.testing.assert_array_equal(flat, flat[:, ix][:, inv.ravel()])
        values = dict(zip(names, raw, strict=True))
        assert not values["relationOff"].any()
        if key is None:
            read.prior.check()
            assert str(f["weights"]) == source.LOCK and names == read.fit.READ
            assert not values["experienceOff"].any()
            assert f["folded_error"] < 1e-8 and abs(f["alarm_checks"]).max() < 1e-8
            with np.load(read.prior.REFERENCE.PATHS["0.8B"]) as ref:
                for k in ("mixed", "scale"):
                    np.testing.assert_array_equal(f[k], ref[k])
            alarm = f["alarm"]
            assert alarm.shape == (256, 9, 4) and np.isfinite(alarm).all()
        else:
            assert (
                str(f["backbone"]) == key
                and names == transfer.NAMES
                and f["off_error"] < 1e-8
            )
            assert (
                model.sha(earlier.REFERENCES[key])
                == earlier.REF_HASH[list(BACKBONES).index(key)]
            )
            with np.load(earlier.REFERENCES[key]) as ref:
                for k in ("mixed", "scale", "revision", "backbone"):
                    np.testing.assert_array_equal(f[k], ref[k])
            alarm = None
        with np.load(source.WEIGHTS) as w:
            a, b = w["internal"]
            m = f["mixed"]
            z = (
                np.einsum("...i,kij,...j->...k", x[..., 0, :] @ a, m, x[..., 1, :] @ b)
                / f["scale"]
            )
            np.testing.assert_allclose(values["linearized"], z, rtol=0, atol=1e-10)
            if key is None:
                for k in ("direct", "mixed", "mlp6", "mlp64"):
                    rows = torch.from_numpy(x.reshape(-1, 2, 8))
                    if k == "direct":
                        a, b = w[k]
                        prod = (x[..., 0, :] @ a) * (x[..., 1, :] @ b)
                        h = prod[..., ::2] - prod[..., 1::2]
                        s = h - h.mean(-1, keepdims=True)
                    elif k == "mixed":
                        a, b = w["mixed"]
                        s = (
                            np.einsum(
                                "...i,kij,...j->...k",
                                x[..., 0, :] @ a,
                                m,
                                x[..., 1, :] @ b,
                            )
                            / f["scale"]
                        )
                    else:
                        s = (
                            read.fit.read(None, rows, torch.from_numpy(w[k]), k)
                            .numpy()
                            .reshape(z.shape)
                        )
                    np.testing.assert_allclose(values[k], s, rtol=0, atol=1e-10)
        return values, alarm


def forecast(d, stop, x, j, values, baseline, models):
    h, p = np.indices(stop.shape)
    idx = h, p, stop
    chosen = j[idx]
    assert ((0 <= chosen) & (chosen <= stop) & (stop < 4)).all()
    b, steps, flips = d["base"], d["steps"], d["flips"]
    when = steps[h, stop]
    active = np.arange(64) >= when[..., None] + 2
    f = np.where(active, d["verified"][h, p, chosen], b)
    wrong = (flips >> chosen) & 1
    np.testing.assert_array_equal(x[idx][..., 1, 3], wrong)
    z, change, fault = np.moveaxis(d["state"], -1, 0)
    key = pooling.fit.study.partitions(z, change, fault, wrong, stop, active, b, f)[
        "disagree"
    ]
    assert audit.audit(key, steps, flips)[1] == 0.0
    alphas = {
        "none": np.zeros_like(b),
        "full": active.astype(float),
        "group": np.where(active, baseline[key], 0.0),
    }
    for name in NAMES:
        if name in alphas:
            continue
        k = (
            "internal"
            if name in CANDIDATES or name == "relationOff"
            else "linearized"
            if name.endswith("-fast")
            else name
        )
        v = (
            x[idx].reshape(*stop.shape, 16)
            if name == "raw"
            else np.tanh(values[name][idx])
        )
        adjusted = pooling.adjust(key, baseline, v, models[k])
        alphas[name] = np.where(active, adjusted, 0.0)
    alpha = np.stack([alphas[k] for k in NAMES])
    pred = b + alpha * (f - b)
    assert np.isfinite(alpha).all() and 0 <= alpha.min() <= alpha.max() <= 1
    assert -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
    reports = []
    visible = np.where(np.arange(64) >= when[..., None], chosen[..., None] + 1, 0)
    for a, v in zip(alpha, pred, strict=True):
        np.testing.assert_array_equal(v[~active], b[~active])
        count, err = audit.audit(np.stack([visible, a, v], -1), steps, flips)
        assert count > 0 and err < 1e-10
        reports.append(err)
    return chosen, alpha, pred, np.array(reports)


def prepare(locks):
    assert len(locks) == 4 and model.sha(source.WEIGHTS) == source.LOCK
    baseline, models = pooling.material(LOCK)
    with np.load(source.PATH) as f:
        for name, value in source.prepare().items():
            np.testing.assert_array_equal(f[name], value)
        x, j = f["x"], f["j"]
    values, alarm = checked(read.PATH, x, locks[0])
    values["internal-fast"] = values["linearized"]
    for key, lock in zip(BACKBONES, locks[1:], strict=True):
        row, _ = checked(BACKBONES[key], x, lock, key)
        values[key] = row["internal"]
        values[key + "-fast"] = row["linearized"]
    with np.load(data.PATH) as f:
        d = {k: f[k] for k in f.files}
    rank = source.data.rank
    rank.audit(alarm[:, :, rank.T], d["flips"])
    for v in values.values():
        rank.audit(v[:, :, rank.T], d["flips"])
    stops = earlier.schedule(d["x"], alarm)
    rows = [forecast(d, s, x, j, values, baseline, models) for s in stops]
    chosen, alpha, pred, errors = map(np.stack, zip(*rows, strict=True))
    assert pred.shape == alpha.shape == (2, 18, 256, 9, 64)
    return {
        "locks": np.array(locks),
        "names": np.array(NAMES),
        "schedules": np.array(SCHEDULES),
        "forecast": pred,
        "stop": stops,
        "choices": chosen,
        "alpha": alpha,
        "errors": errors,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1:]))
