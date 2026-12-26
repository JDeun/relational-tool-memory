"""R1039. Cross-fit the event-time prior and preserve conditional outcome beliefs."""

import sys

import numpy as np
import rtm_age_prevalence as freq
import torch

score = freq.score
source, b, digest = score.forecast, score.b, score.digest
PATH = score.root / "rtm-autoresearch-1039-inputs.json.gz"


def encode(z, f):
    q = z[..., 1:, :].sum((-2, -1))
    before = z[..., 0, :].sum(-1)
    f = np.broadcast_to(f, q.shape)
    active = (q > 0) & (before > 0)
    left = z.copy()
    left[..., 0, :] *= np.divide(1 - f, before, out=np.ones_like(q), where=active)[
        ..., None
    ]
    left[..., 1:, :] *= np.divide(f, q, out=np.ones_like(q), where=active)[
        ..., None, None
    ]
    np.testing.assert_allclose(left.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        left[..., 1:, :].sum((-1, -2))[active], f[active], atol=1e-10, rtol=0
    )
    np.testing.assert_array_equal(left[..., 0, :, :], z[..., 0, :, :])
    x = np.stack([left, z], -3).reshape(*q.shape, 16) / 2
    assert x.min() >= 0 and np.isfinite(x).all()
    return x


def held():
    states = score.frozen()
    h, key = source.learn()
    f = freq.cumulative(h[3, 0])
    x = [
        encode(states[k][..., 3, :, :, :], f).reshape(-1, 64, 16)
        for k in ("pairs", "mixed")
    ]
    assert [v.shape for v in x] == [(128, 64, 16), (64, 64, 16)]
    return np.concatenate(x), key


def schedule(phase, excluded):
    active = np.isin(phase[0], [1, 2])
    np.testing.assert_array_equal(active[0], active[1])
    include = np.flatnonzero(np.arange(4) != excluded)
    rows = active[0, include].reshape(24, 64)
    assert rows.any(-1).all() and not phase[1, :, include].any()
    return source.age.schedule(rows.argmax(-1), rows.sum(-1), 24)


def prepare():
    data, base = source.prior.cal.task.load()
    run = source.plan.run
    archive, key = run.published()
    visible, phase, prior_key = source.prior.teacher.pairing()
    test, test_key = held()
    assert key == base["trainSource"] == prior_key == test_key
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    ref = 2 * np.array(data["train"]["x"]).reshape(2, 8, 8, 64, 2, 4, 2)
    train = np.empty((2, 8, 8, 64, 16))
    folds = []
    drift = 0.0
    for i, v in enumerate(run.versions):
        h = schedule(phase, i % 4)
        with run.twins.active(v):
            part = source.batch(weights, archive["entries"][str(v)], i, 2, h).reshape(
                2, 8, 4, 64, 4, 2
            )
        drift = max(drift, float(np.abs(part[:, :, 0] - ref[:, i, :, :, 1]).max()))
        assert drift < 1e-10
        train[:, i] = encode(part[:, :, 3], freq.cumulative(h[3, 0]))
        folds.append({"run": v, "omit": i % 4, "schedule": digest(h.tolist())})
        print(v, drift, file=sys.stderr, flush=True)
    assert all(folds[i]["schedule"] == folds[i + 4]["schedule"] for i in range(4))
    pair = train.reshape(2, 2, 4, 8, 64, 16)
    np.testing.assert_allclose(
        pair[:, 0][~visible], pair[:, 1][~visible], rtol=0, atol=1e-12
    )
    x = train.reshape(128, 64, 16)
    assert x.shape[:-1] == np.asarray(data["train"]["y"]).shape
    return {
        "run": 1039,
        "training": key,
        "source": score.SOURCE,
        "folds": folds,
        "drift": drift,
        "bridges": data["bridges"],
        "order": data["order"],
        "train": {"x": x.tolist(), "y": data["train"]["y"]},
        "held": {"x": test.tolist()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), doc["drift"])
