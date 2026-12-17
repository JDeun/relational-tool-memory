"""R1139–40. Cross-block prediction of the frozen internal signal from direct readers."""

import numpy as np
import rtm_record_evidence_score as prior
import torch

update, b, digest, study = prior.test, prior.b, prior.digest, prior.study
PATH = study.root / "rtm-autoresearch-1140-forecasts.json.gz"


def project(x, s):
    assert x.shape == s.shape + (3,) and len(x) == 2
    estimate = np.zeros_like(s)
    stats = []
    for j in range(2):
        train = x[1 - j].reshape(-1, 3)
        response = s[1 - j].ravel()
        coef, _, rank, _ = np.linalg.lstsq(train, response, rcond=None)
        orth = float(abs(train.T @ (response - train @ coef)).max())
        assert orth < 1e-9
        estimate[j] = x[j] @ coef
        err = ((s[j] - estimate[j]) ** 2).sum()
        den = (s[j] ** 2).sum()
        stats.append(
            {
                "excluded": j,
                "weights": coef.tolist(),
                "rank": int(rank),
                "orthogonality": orth,
                "explained": float(1 - err / den) if den else None,
            }
        )
    residual = s - estimate
    np.testing.assert_allclose(estimate + residual, s, atol=1e-12, rtol=0)
    return estimate, residual, stats


def prepare():
    previous = b.fresh.read(update.PATH)
    assert digest(previous) == prior.LOCK and previous == update.prepare()
    cal = b.fresh.read(update.source.cal.PATH)
    assert digest(cal) == update.source.CALIBRATION
    ref = cal["outputs"]["evidence"]
    direct = b.fresh.read(study.direct.PATH)
    assert digest(direct) == update.source.BILINEAR
    signals = direct["outputs"]
    q = np.asarray(signals["bilinear"]["discount"])
    r = np.asarray(ref["r"])
    x = np.stack(
        [
            np.asarray(signals[name]["signal"]).reshape(q.shape)
            for name in ("bilinear", "linear", "reverse")
        ],
        -1,
    )
    rows = np.asarray(study.direct.read()["held"]["x"])
    f = (4 * (rows[..., 7] - rows[..., 15])).reshape(q.shape)
    history = b.fresh.read(study.PATH)
    assert digest(history) == previous["prior"]
    stats, outputs = {}, {}
    ones = np.ones_like(q)

    def route(s):
        return update.route(q, r, s, ones, ones)["align"]

    np.testing.assert_allclose(
        route(np.zeros_like(q)), ref["weight"], atol=1e-12, rtol=0
    )
    for m, meta in history["proofs"].items():
        path = study.root / f"rtm-autoresearch-1007-{m}.json.gz"
        assert b.decoder.sha256_file(path) == meta["sha256"]
        raw, checks = study.internal.verify(m, b.fresh.read(path))
        assert checks["valid"]
        d = (raw["prior"] - raw["frozen"]).reshape(q.shape)
        signal = (raw["learned"] - raw["frozen"]).reshape(q.shape)
        stats[m], outputs[m] = {}, {}
        for name, u in (("align", d), ("external", f)):
            direction = np.sign(u)
            s = signal * direction
            basis = x * direction[..., None]
            a, c, stats[m][name] = project(basis, s)
            assert not np.any(a[direction == 0])
            off, zero, _ = project(basis, np.zeros_like(s))
            assert not off.any() and not zero.any()
            np.testing.assert_allclose(
                route(a + c),
                previous["outputs"][m]["evidence_internal_" + name],
                rtol=0,
                atol=1e-12,
            )
            for k, v in (("fit", a), ("residual", c), ("reverse", -c)):
                outputs[m]["projection_" + name + "_" + k] = route(v).tolist()
    return {"run": 1140, "source": prior.LOCK, "outputs": outputs, "fits": stats}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    record = prepare()
    b.fresh.write(PATH, record)
    print(digest(record))
