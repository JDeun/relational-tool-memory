"""R1666. Predict a sender's readout from the receiver's duration filter."""

import numpy as np
import rtm_trust_reliability_mismatch as sender
import torch

seal, mix, b, prior = sender.seal, sender.mix, sender.b, sender.prior
data = seal.fixed.direct.data
PATH = seal.root / "rtm-autoresearch-1666-receiver.npz"
LOCK = "8dcaf84107c6908aecd822098257320856de58f85e7ff79a421bf701fc8c2b33"
SCENARIOS = ("clean", "receiver", "donor")
MODES = sender.MODES


def duration(z, f):
    assert z.shape[1:] == (64, 4, 2)
    x = data.encode(z, f)
    np.testing.assert_array_equal(x[..., 8:] * 2, z.reshape(len(z), 64, 8))
    return x


def calibrate(names):
    states = data.score.frozen()
    schedule, key = data.source.learn()
    doc = b.fresh.read(data.PATH)
    assert mix.digest(doc) == seal.fixed.direct.SOURCE and doc["training"] == key

    def collect(index):
        return np.concatenate(
            [
                states[k][..., index, :, :, :].reshape(-1, 64, 4, 2)
                for k in ("pairs", "mixed")
            ]
        )

    assert data.source.age.MODES[2] == "duration"
    np.testing.assert_array_equal(
        duration(collect(3), data.freq.cumulative(schedule[3, 0])), doc["held"]["x"]
    )
    f = data.freq.cumulative(schedule[2, 0])
    x = duration(collect(2), f)
    labels = prior.teacher_signals(names)
    np.testing.assert_allclose(
        (labels**2).mean(0), sender.second_moment(names), rtol=1e-12, atol=0
    )
    return f, prior.calibrate(x, labels)


def prepare():
    assert seal.sha(sender.PATH) == LOCK
    items, _, key = seal.load()
    x = np.asarray([e["x"] for e in items])
    signals = mix.signals(x, items)
    names = list(signals)
    donor, mask = sender.plan()
    with np.load(sender.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key and f["readers"].tolist() == names
        np.testing.assert_array_equal(f["donor"], donor)
        np.testing.assert_array_equal(f["mask"], mask)
        original = f["forecasts"][:, :, 3]
        moments = f["moments"]
        np.testing.assert_array_equal(moments, sender.second_moment(names))
    clock, (w, c, var) = calibrate(names)
    z = mix.extract(items, x)[0]["D"].reshape(256, 64, 4, 2)
    np.testing.assert_allclose(
        z[..., 1].sum(-1),
        sender.trial.parent()["D"].reshape(256, 64),
        atol=1e-10,
        rtol=0,
    )
    u = (prior.features(duration(z, clock)) @ w + c).T.reshape(6, 256, 64)
    assert np.isfinite(u).all()
    pred = []
    probs = []
    for j, m in enumerate(names):
        s = np.asarray(signals[m]["residual"], dtype=float).reshape(256, 64)
        p, g = sender.apply_fault(z, s, u[j], var[j], moments[j], donor, mask)
        np.testing.assert_array_equal(p[:, 3], original[j])
        pred.append(p)
        probs.append(g)
    return {
        "source": np.array(key),
        "parent": np.array(LOCK),
        "readers": np.array(names),
        "scenarios": np.array(SCENARIOS),
        "modes": np.array(MODES),
        "forecasts": np.stack(pred),
        "weights": np.stack(probs),
        "variance": var,
        "matrix": w,
        "bias": c,
        "proxy": u,
        "duration": z,
        "clock": clock,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(PATH))
