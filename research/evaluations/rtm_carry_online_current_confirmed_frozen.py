"""R2894–2895. Freeze the four conditional readers and every control before labels."""

import sys

import numpy as np
import rtm_carry_online_current_confirmed_read as read
import torch

evidence, data, model, fit = read.evidence, read.data, read.model, read.fit
prior, earlier = evidence.previous, read.earlier
PATH = data.PATH.with_name("rtm-autoresearch-2895-confirmed-frozen.npz")
BACKBONES = {
    k: PATH.with_name(f"rtm-autoresearch-{i}-response-{suffix}.npz")
    for i, (k, suffix) in enumerate(
        zip(prior.PORTS, ("2b", "olmo", "gemma"), strict=True), 2891
    )
}
NAMES, CANDIDATES, CONTROLS = prior.LABELS, prior.MODELS, prior.CONTROLS
SCHEDULES = earlier.SCHEDULES


def responses(u, locks):
    assert len(locks) == 4
    read.prior.check()
    key = model.sha(evidence.EXPORT)
    with np.load(evidence.EXPORT) as f:
        assert set(f.files) == {"x", "w", "source", "train"}
        for k, v in evidence.export(u).items():
            np.testing.assert_array_equal(v, f[k])
        weights = f["w"]
    assert model.sha(read.PATH) == locks[0]
    with (
        np.load(read.PATH) as f,
        np.load(read.prior.REFERENCE.PATHS["0.8B"]) as ref,
        np.load(fit.PATH) as w,
    ):
        assert str(f["input"]) == key and tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        for name in ("checks", "alarm_checks"):
            assert f[name].shape == (6,) and abs(f[name]).max() < 1e-8
        alarm = f["alarm"]
        assert alarm.shape == (256, 9, 4) and np.isfinite(alarm).all()
        raw = f["scores"]
        assert raw.shape == (len(fit.READ), len(u), 4) and np.isfinite(raw).all()
        values = dict(zip(fit.READ, raw, strict=True))
        assert not values["relationOff"].any()
        direct = fit.prior.study.prev.reconstruct(
            u, "direct", w["direct"], ref["mixed"], ref["scale"]
        )
        np.testing.assert_allclose(values["direct"], direct, atol=1e-10, rtol=0)
        signals = {
            "0.8B": values["internal"],
            "relationOff": values["relationOff"],
            "gatedDirect": values["direct"],
            "0.8B-fast": prior.linear(u, weights, ref["mixed"], ref["scale"]),
        }
    for i, (name, path) in enumerate(BACKBONES.items()):
        assert (
            model.sha(path) == locks[i + 1]
            and model.sha(earlier.REFERENCES[name]) == earlier.REF_HASH[i]
        )
        with np.load(path) as f, np.load(earlier.REFERENCES[name]) as ref:
            assert str(f["input"]) == key and str(f["backbone"]) == name
            assert tuple(f["names"]) == ("internal", "relationOff", "linearized")
            for k in ("mixed", "scale", "revision", "backbone"):
                np.testing.assert_array_equal(f[k], ref[k])
            assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
            assert int(f["unique"]) == len(u) and f["off_error"] < 1e-8
            np.testing.assert_array_equal(f["ordinary"], [6, 0])
            y = f["scores"]
            assert y.shape == (3, len(u), 4) and np.isfinite(y).all() and not y[1].any()
            np.testing.assert_allclose(
                y[2],
                prior.linear(u, weights, f["mixed"], f["scale"]),
                atol=1e-10,
                rtol=0,
            )
            signals[name], signals[name + "-fast"] = y[0], y[2]
    return alarm, signals


def forecasts(d, j, s, q, live, idx, stop, signals):
    h, p = np.indices(stop.shape)
    pos = h, p, stop
    selected = j[pos]
    assert ((0 <= selected) & (selected <= stop) & (stop < 4)).all()
    wrong = (d["flips"] >> selected) & 1
    b = d["base"]
    columns, f, active = fit.train.features(
        b, d["verified"][h, p, selected], d["steps"][h, stop], stop, wrong
    )
    _, design, _ = fit.base.prior.features(columns, b, f, s[pos], q[pos])
    valid = live[pos]
    assert (valid <= active).all()
    predicted = {"none": b, "full": f}
    lookup = idx[pos]
    common = fit.fixed()
    with np.load(fit.PATH) as w:
        for k, raw in signals.items():
            np.testing.assert_array_equal(
                lookup == len(raw), np.broadcast_to(wrong[..., None] == 0, lookup.shape)
            )
            values = np.pad(np.tanh(raw), ((0, 1), (0, 0)))[lookup]
            z = values[..., 0, :] - values[..., 1, :]
            assert not z[wrong == 0].any()
            theta = w["direct_theta" if k == "gatedDirect" else "internal_theta"]
            a = fit.gate(
                torch.from_numpy(design),
                common,
                torch.from_numpy(z),
                torch.from_numpy(theta),
                torch.from_numpy(valid),
            ).numpy()
            predicted[k] = fit.prior.prediction(a, b, f)
    pred = np.stack([predicted[k] for k in NAMES])
    for key, v in predicted.items():
        np.testing.assert_array_equal(v[~active], b[~active])
        if key in signals:
            same = (wrong[..., None] == 0) | ~valid
            np.testing.assert_array_equal(v[same], predicted["relationOff"][same])
    assert np.isfinite(pred).all() and pred.min() >= -1e-11 and pred.max() <= 1 + 1e-11
    count, err = prior.prev.score.trial.prefix.audit(
        np.moveaxis(pred, 0, -1), d["steps"], d["flips"]
    )
    assert count > 0 and err < 1e-10
    return pred, selected, np.array([count, err])


def prepare(locks):
    d, j, s, q, live, u, idx = evidence.load()
    alarm, signals = responses(u, locks)
    rank = evidence.ref.source.data.rank
    rank.audit(alarm[:, :, rank.T], d["flips"])
    stops = earlier.schedule(d["x"], alarm)
    forecasts_by_schedule = [
        forecasts(d, j, s, q, live, idx, stop, signals) for stop in stops
    ]
    pred, selected, errors = map(np.stack, zip(*forecasts_by_schedule, strict=True))
    assert pred.shape == (2, 12, 256, 9, 64)
    return {
        "locks": np.array(locks),
        "names": np.array(NAMES),
        "schedules": np.array(SCHEDULES),
        "forecast": pred,
        "stop": stops,
        "choices": selected,
        "errors": errors,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    model.save(PATH, prepare(sys.argv[1:]))
