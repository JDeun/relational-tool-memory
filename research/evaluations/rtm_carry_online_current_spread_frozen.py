"""R2651. Freeze propagation predictions and time-dependent weights before outcomes."""

import sys

import numpy as np
import rtm_carry_online_current_pool_propagate_fit as fit
import rtm_carry_online_current_spread_laws as laws
import rtm_carry_online_current_spread_read as read
import rtm_carry_online_current_spread_transfer as transfer
import rtm_carry_online_current_trust_frozen as earlier
import rtm_carry_online_current_trust_pooling_score as pooling
import torch

source = read.source
data = source.source
model = read.model
audit = pooling.score.trial.prefix
PATH = source.PATH.with_name("rtm-autoresearch-2651-spread-frozen.npz")
LOCK = "6479823628abda626636b73ae6a67a8111d2164eb62a8d30719641f4791125ba"
SCHEDULES = earlier.SCHEDULES
BACKBONES = {
    k: PATH.with_name(f"rtm-autoresearch-{n}.npz") for k, n in transfer.FILES.items()
}
CANDIDATES = ("internal", *BACKBONES)
CONTROLS = (
    "local",
    "channel",
    "relationOff",
    "direct",
    "mlp6",
    "mlp64",
    "mixed",
    "permuted",
    "features",
    "constant",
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


def forecast(d, stop, x, j, values, q, heads):
    h, p = np.indices(stop.shape)
    idx = h, p, stop
    chosen = j[idx]
    assert ((0 <= chosen) & (chosen <= stop) & (stop < 4)).all()
    b, steps, flips = d["base"], d["steps"], d["flips"]
    when = steps[h, stop]
    wrong = (flips >> chosen) & 1
    np.testing.assert_array_equal(x[idx][..., 1, 3], wrong)
    columns, f, active = fit.train.features(
        b, d["verified"][h, p, chosen], when, stop, wrong
    )
    features = fit.base.original.prev.fit.features(columns, f - b, True)
    choices = q[idx].copy()
    np.testing.assert_allclose(choices[..., 2], f, rtol=0, atol=1e-11)
    choices[..., 2] = f
    pred = {"none": b, "full": f, "local": choices[..., 0], "channel": choices[..., 1]}
    v = {k: np.tanh(z[idx]) for k, z in values.items()}
    weights = []
    for name in NAMES:
        if name in pred:
            continue
        k = (
            "internal"
            if name in CANDIDATES or name == "relationOff"
            else "linearized"
            if name.endswith("-fast")
            else name
        )
        column = name if name not in ("constant", "features") else k
        a = fit.design(features, v, column)
        w = fit.simplex(a @ heads[k].T)
        w[~active] = [0.0, 0.0, 1.0]
        pred[name] = (w * choices).sum(-1)
        if name in CANDIDATES:
            weights.append(w)
    preds = np.stack([pred[k] for k in NAMES])
    alpha = np.stack(weights)
    assert np.isfinite(preds).all() and preds.min() >= 0 and preds.max() <= 1 + 1e-12
    np.testing.assert_array_equal(
        preds[:, ~active], np.broadcast_to(b[~active], (len(preds), (~active).sum()))
    )
    visible = np.where(np.arange(64) >= when[..., None], chosen[..., None] + 1, 0)
    checks = []
    for z in (visible[..., None], np.moveaxis(preds, 0, -1), *weights):
        n, err = audit.audit(z, steps, flips)
        assert n > 0 and err < 1e-10
        checks.append(err)
    return chosen, alpha, preds, np.array(checks)


def prepare(locks):
    assert len(locks) == 4 and model.sha(source.WEIGHTS) == source.LOCK
    heads, _ = fit.load(LOCK)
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
    with np.load(laws.PATH) as doc:
        q = laws.verify(doc, d, j)
    rows = [forecast(d, s, x, j, values, q, heads) for s in stops]
    chosen, alpha, pred, errors = map(np.stack, zip(*rows, strict=True))
    assert pred.shape == (2, 20, 256, 9, 64) and alpha.shape == (2, 4, 256, 9, 64, 3)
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
