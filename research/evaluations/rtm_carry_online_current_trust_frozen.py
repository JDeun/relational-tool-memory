"""R2460–2462. Freeze every forecast, risk control and response weight before outcomes."""

import sys

import numpy as np
import rtm_carry_online_current_trust_read as read
import rtm_carry_online_current_trust_transferred as large
import torch

model = read.model
fit = read.fit
port = read.port
study = fit.rank.previous
SOURCE = read.responses.PATH
PATH = SOURCE.with_name("rtm-autoresearch-2462-trust-frozen.npz")
BACKBONES = {
    k: SOURCE.with_name(f"rtm-autoresearch-{v}.npz") for k, v in large.FILES.items()
}
REFERENCES = {
    k: SOURCE.with_name(f"rtm-autoresearch-{v}.npz") for k, v in port.OUTPUTS.items()
}
REF_HASH = [
    "f0dff9736c5e642f350bc9f1364e72ddfc5a6df1db53e5ac374ebef050e904f1",
    "a3a3cc92c8d699040bcadecbbc93849b5a04c3c78acf286bf50fcaed92ffadb8",
    "9e562b7fed552a5e8dd41c76c4a58a2583d09c6db59aa07ebf52047c36ade25c",
]
SCHEDULES = ("alarm", "fourth")
BASE = tuple(k for k in fit.READ if k != "relationOff")
NAMES = (
    "none",
    "full",
    "conditional",
    "half",
    *BASE,
    *(k + s for k in BACKBONES for s in ("", "-fast")),
    *("cal_" + k for k in BASE),
    "optimal",
    "limited",
    *("paired_" + k for k in BASE),
)
CANDIDATES = ("internal", *BACKBONES, "cal_internal", "paired_internal")


def sigmoid(raw):
    return (2 * torch.from_numpy(raw)).sigmoid().numpy()


def check_scores(raw, x, w):
    assert raw.shape == (6, 256, 9, 4) and np.isfinite(raw).all()
    s = dict(zip(fit.READ, raw, strict=True))
    assert not s["relationOff"].any()
    u, v = x[..., 0, :], x[..., 1, :]
    a, b = w["direct"]
    z = (u @ a) * (v @ b)
    h = z[..., ::2] - z[..., 1::2]
    np.testing.assert_allclose(s["direct"], h[..., 3] - h.mean(-1), atol=1e-10, rtol=0)
    m = model.read(
        None, torch.from_numpy(x.reshape(-1, 2, 8)), torch.from_numpy(w["mlp"]), "mlp"
    )
    np.testing.assert_allclose(m.numpy(), s["mlp"].ravel(), atol=1e-10, rtol=0)
    for k in ("linearized", "mixed"):
        np.testing.assert_allclose(
            s[k], ((u @ w[k + "_matrix"]) * v).sum(-1), atol=1e-10, rtol=0
        )


def local(x, lock):
    assert model.sha(read.PATH) == lock
    read.check()
    with (
        np.load(read.PATH) as f,
        np.load(port.WEIGHTS) as w,
        np.load(read.paired.PATH) as pair,
        np.load(read.cal.PATH) as cal,
    ):
        assert str(f["source"]) == model.sha(SOURCE)
        assert tuple(f["locks"]) == read.LOCKS and tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        for k in ("original", "paired", "alarm"):
            checks = f[k + "_checks"]
            assert checks.shape == (6,) and abs(checks).max() < 1e-8
        alarm = f["alarm"]
        assert alarm.shape == (256, 9, 4) and np.isfinite(alarm).all()
        raw, second = f["original_scores"], f["paired_scores"]
        check_scores(raw, x, w)
        check_scores(second, x, pair)
        wrong = x[..., 1, 3].astype(int)
        index = 2 * np.arange(4) + wrong
        assert w["constants"][0] == 1.0
        out = {
            "none": np.zeros_like(alarm),
            "full": np.ones_like(alarm),
            "conditional": w["constants"][1:][wrong],
            "half": np.full_like(alarm, 0.5),
            "optimal": pair["optimal"][index],
            "limited": pair["base"][index],
        }
        for i, name in enumerate(fit.READ):
            a = sigmoid(raw[i])
            mapping = np.empty_like(a)
            for bit in (0, 1):
                sel = wrong == bit
                mapping[sel] = read.cal.apply(a[sel], *cal[f"{name}_{bit}"])
            centered = read.paired.adjust(
                torch.from_numpy(second[i]),
                torch.from_numpy(index),
                torch.from_numpy(pair["base"]),
                torch.from_numpy(pair["centers"][i]),
            ).numpy()
            if name == "relationOff":
                for v, k in (
                    (a, "half"),
                    (mapping, "conditional"),
                    (centered, "limited"),
                ):
                    np.testing.assert_allclose(v, out[k], rtol=0, atol=1e-12)
            else:
                out[name] = a
                out["cal_" + name] = mapping
                out["paired_" + name] = centered
    return alarm, out


def transferred(x, key, lock, ref_lock):
    assert model.sha(BACKBONES[key]) == lock and model.sha(REFERENCES[key]) == ref_lock
    with np.load(BACKBONES[key]) as f, np.load(REFERENCES[key]) as ref:
        for k in (
            "revision",
            "scale",
            "mixed",
            "compact",
            "backbone",
            "weights",
            "names",
            "ordinary",
        ):
            np.testing.assert_array_equal(f[k], ref[k])
        assert str(f["input"]) == model.sha(SOURCE) and str(f["backbone"]) == key
        assert tuple(f["names"]) == ("internal", "relationOff", "linearized")
        assert abs(f["checks"]).max() < 1e-8 and 0 <= f["off_error"] < 1e-8
        assert (f["seconds"] > 0).all() and f["setup"] > 0
        s = f["scores"]
        assert s.shape == (3, 256, 9, 4) and np.isfinite(s).all() and not s[1].any()
        _, ix, inv = np.unique(
            x.reshape(-1, 2, 8), axis=0, return_index=True, return_inverse=True
        )
        assert int(f["unique"]) == len(ix)
        values = s.reshape(3, -1)
        np.testing.assert_array_equal(values, values[:, ix][:, inv.ravel()])
        fast = ((x[..., 0, :] @ f["compact"]) * x[..., 1, :]).sum(-1)
        np.testing.assert_allclose(s[2], fast, atol=1e-10, rtol=0)
        return sigmoid(s[0]), sigmoid(s[2])


def schedule(x, alarm):
    (w,) = read.alarm.weights()
    logits = np.log(
        (x[:, :, :4, 0, 5] + 1e-5) / (float(w["cut"]) + 1e-5)
    ) + 2 * np.tanh(alarm)
    early = study.test.old.decisions(logits[..., :3])
    return np.stack([early, np.full_like(early, 3)])


def forecast(base, branches, steps, flips, j, stop, alpha):
    h, p = np.indices(stop.shape)
    chosen = j[h, p, stop]
    assert ((0 <= chosen) & (chosen <= stop) & (stop < 4)).all()
    when = steps[h, stop]
    seen = np.arange(64) >= when[..., None] + 2
    full = np.where(seen, branches[h, p, chosen], base)
    weights = alpha[:, h, p, stop]
    pred = base + weights[..., None] * (full - base)
    assert pred.min() >= -1e-12 and pred.max() <= 1 + 1e-12
    np.testing.assert_array_equal(
        pred[:, ~seen], np.broadcast_to(base[~seen], (len(alpha), int((~seen).sum())))
    )
    errors = []
    for a, y in zip(weights, pred, strict=True):
        visible = np.stack(
            [
                y,
                np.where(seen, a[..., None], 0),
                np.where(np.arange(64) >= when[..., None], chosen[..., None] + 1, 0),
            ],
            -1,
        )
        count, err = study.trial.prefix.audit(visible, steps, flips)
        assert count > 0 and err < 1e-10
        errors.append(err)
    return chosen, weights, pred, np.array(errors)


def prepare(locks):
    assert len(locks) == 4
    with np.load(SOURCE) as f:
        for k, v in read.responses.prepare().items():
            np.testing.assert_array_equal(f[k], v)
        x, j = f["x"], f["j"]
    alarm, out = local(x, locks[0])
    for key, lock, ref in zip(BACKBONES, locks[1:], REF_HASH, strict=True):
        out[key], out[key + "-fast"] = transferred(x, key, lock, ref)
    assert len(out) == len(NAMES) and set(out) == set(NAMES)
    alpha = np.stack([out[k] for k in NAMES])
    assert np.isfinite(alpha).all() and alpha.min() >= 0 and alpha.max() <= 1
    with np.load(read.data.PATH) as data:
        flips = data["flips"]
        audit = read.responses.data.rank
        audit.audit(np.moveaxis(alpha, 0, -1)[:, :, audit.T], flips)
        audit.audit(alarm[:, :, audit.T], flips)
        stops = schedule(data["x"], alarm)
        args = [data[k] for k in ("base", "verified", "steps")]
        rows = [forecast(*args, flips, j, stop, alpha) for stop in stops]
        chosen, weight, pred, errors = map(np.stack, zip(*rows, strict=True))
        assert pred.shape == (2, len(NAMES), 256, 9, 64)
        wrong = (flips[None] >> chosen) & 1
        np.testing.assert_array_equal(
            pred[:, NAMES.index("none")], np.stack([args[0]] * 2)
        )
    return {
        "locks": np.array(locks),
        "names": np.array(NAMES),
        "schedules": np.array(SCHEDULES),
        "forecast": pred,
        "stop": stops,
        "choices": chosen,
        "wrong": wrong,
        "alpha": weight,
        "errors": errors,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1:]))
