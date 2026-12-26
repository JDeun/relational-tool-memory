"""R1063. Matched direct response-curve controls without held outcomes."""

import numpy as np
import rtm_recheck_curve as curve
import rtm_recheck_curve_fit as fit
import torch

b, root, digest = curve.b, curve.root, curve.digest
model = curve.direct.model
PATH = root / "rtm-autoresearch-1063-forecasts.json.gz"


def straight(rows):
    x = np.asarray(rows)
    a, c = 8 * x[..., 1], 8 * x[..., 15]
    y = a[..., None] + (c - a)[..., None] * np.arange(5) / 4
    y[..., 4] = c
    out = curve.encode(y)
    np.testing.assert_array_equal(out[..., [0, 1, 14, 15]], x[..., [0, 1, 14, 15]])
    return out.tolist()


def predict(rows, s):
    z = fit.masses(torch.tensor(rows, dtype=torch.float64))
    signal = torch.tensor(s, dtype=torch.float64).reshape(-1)
    assert (
        len(signal) == len(z) == 12288
        and signal.isfinite().all()
        and signal.abs().max() <= 1
    )
    return curve.direct.split(fit.combine(z, signal).numpy())


def prepare():
    doc = b.fresh.read(curve.PATH)
    assert doc == curve.prepare()
    rows = doc["held"]["x"]
    assert set(doc["held"]) == {"x"}
    ref = curve.replay.score.forecasts(curve.replay.score.frozen())
    for k, v in predict(rows, np.zeros(12288)).items():
        np.testing.assert_allclose(v, ref[k]["age_both"], atol=1e-10, rtol=0)
    out = {}
    for mode in ("linear", "bilinear", "reverse", "straight"):
        train = doc
        if mode == "straight":
            train = doc | {
                k: doc[k] | {"x": straight(doc[k]["x"])} for k in ("train", "held")
            }
        reverse = mode == "reverse"
        fn = model.linear if mode == "linear" else model.bilinear

        def call(m, d, w, read=fn):
            return read(m, d, w).sigmoid() - 0.5

        w, loss = fit.fit(train, call, "cpu", reverse)
        m, d, z = fit.inputs(train["held"]["x"], "cpu", reverse)
        s = call(m, d, w)
        assert w.norm() > 0 and w.isfinite().all() and not s[::64].any()
        assert (
            not call(m, torch.zeros_like(d), w).any()
            and not call(m, d, torch.zeros_like(w)).any()
        )
        p = predict(rows, s.numpy())
        np.testing.assert_allclose(
            fit.combine(z, s).numpy(),
            np.concatenate([p[k].ravel() for k in ("pairs", "mixed")]),
            atol=2e-6,
            rtol=0,
        )
        out["curve_" + mode] = {
            "s": s.tolist(),
            "matrix": w.tolist(),
            "loss": loss,
            **{k: v.tolist() for k, v in p.items()},
        }
    return {"run": 1063, "source": digest(doc), "outputs": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(doc["source"], digest(doc), flush=True)
