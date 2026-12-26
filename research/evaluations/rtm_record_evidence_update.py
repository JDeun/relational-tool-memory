"""R1138. Update trust on top of the existing best evidence-only return policy."""

import numpy as np
import rtm_record_consensus_score as previous
import rtm_record_return_transfer as source
import torch

study, b, digest, root = (
    previous.study,
    previous.b,
    previous.digest,
    previous.study.root,
)
PATH = root / "rtm-autoresearch-1138-forecasts.json.gz"


def route(q, r, s, d, f):
    assert q.shape == r.shape == s.shape == d.shape == f.shape
    assert (q >= 0).all() and (q <= 1).all() and (r >= 0).all() and (r <= 1).all()
    assert np.isfinite(s).all() and abs(s).max() <= 1
    result = {}
    for name, direction in (
        ("align", np.sign(d)),
        ("external", np.sign(f)),
        ("raw", 1.0),
        ("away", -np.sign(d)),
    ):
        a = q * np.exp(16 * s * direction)
        w = (1 - r) * a / ((1 - q) + a)
        assert w.min() >= 0 and (w <= 1 - r + 1e-14).all()
        result[name] = w
    return result


def prepare():
    history = b.fresh.read(study.PATH)
    assert digest(history) == previous.test.old.LOCK and history == study.prepare()
    original = b.fresh.read(study.direct.PATH)
    assert digest(original) == source.BILINEAR
    calibration = b.fresh.read(source.cal.PATH)
    assert digest(calibration) == source.CALIBRATION
    ref = calibration["outputs"]["evidence"]
    q = np.asarray(original["outputs"]["bilinear"]["discount"])
    r = np.asarray(ref["r"])
    x = np.asarray(study.direct.read()["held"]["x"])
    f = (4 * (x[..., 7] - x[..., 15])).reshape(q.shape)
    assert q.shape == study.SHAPE
    np.testing.assert_allclose((1 - r) * q, ref["weight"], atol=1e-12, rtol=0)
    outputs = {}
    for m, meta in history["proofs"].items():
        path = root / f"rtm-autoresearch-1007-{m}.json.gz"
        assert b.decoder.sha256_file(path) == meta["sha256"]
        raw, checks = study.internal.verify(m, b.fresh.read(path))
        assert checks["valid"]
        d = (raw["prior"] - raw["frozen"]).reshape(q.shape)
        s = (raw["learned"] - raw["frozen"]).reshape(q.shape)
        np.testing.assert_array_equal(raw["restored"], raw["residual"])
        for k in ("removed", "currentOnly", "retracted"):
            z = raw[k].reshape(q.shape)
            np.testing.assert_allclose(
                route(q, r, z, d, f)["align"], ref["weight"], atol=1e-12, rtol=0
            )
        signals = {"internal": s}
        signals.update(
            {
                k: np.array(v["signal"]).reshape(q.shape)
                for k, v in original["outputs"].items()
            }
        )
        arms = {}
        for k, effect in signals.items():
            for name, w in route(q, r, effect, d, f).items():
                arms["evidence_" + k + "_" + name] = w.tolist()
        assert len(arms) == 16
        outputs[m] = arms
    return {
        "run": 1138,
        "prior": digest(history),
        "calibration": digest(calibration),
        "outputs": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
