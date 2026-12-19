"""R1006. Freeze direct predictions without opening the evaluation outcomes."""

import numpy as np
import rtm_pair_horizon_score as model
import rtm_record_pair as data
import rtm_record_pair_fit as fit
import torch

b, root, trial, digest = data.b, data.root, data.trial, data.digest
DIGEST = "42a96eedd008786ffbe3085de50cf05c40fb3060df3419e7f09471d65551f17b"
PATH = root / "rtm-autoresearch-1006-forecasts.json.gz"


def predict(rows, s):
    x = np.asarray(rows)
    u, v, q = 4 * x[..., 7], 4 * x[..., 15], 4 * x[..., 10:12].sum(-1)
    s = np.asarray(s).reshape(q.shape)
    assert np.isfinite(s).all() and np.max(abs(s)) <= 1
    a = fit.discount(torch.from_numpy(q.clip(0, 1)), torch.from_numpy(s)).numpy()
    return (v + a * (u - v)).clip(0, 1), a


def controls(doc):
    rows = doc["held"]["x"]
    result = {}
    for name, func, reverse in [
        ("linear", model.linear, False),
        ("bilinear", model.bilinear, False),
        ("reverse", model.bilinear, True),
    ]:

        def fn(m, d, w, f=func):
            return f(m, d, w).sigmoid() - 0.5

        w, loss = fit.fit(doc, fn, "cpu", reverse)
        m, d, _ = fit.inputs(rows, "cpu", reverse)
        assert w.isfinite().all() and w.norm() > 0
        assert not fn(m, torch.zeros_like(d), w).any()
        assert not fn(m, d, torch.zeros_like(w)).any()
        signal = fn(m, d, w).numpy()
        pred, discount = predict(rows, signal)
        result[name] = {
            "matrix": w.tolist(),
            "loss": loss,
            "signal": signal.tolist(),
            "predictions": pred.tolist(),
            "discount": discount.tolist(),
        }
    return {"run": 1006, "input": digest(doc), "outputs": result}


def read():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == DIGEST and set(doc["held"]) == {"x"}
    held, key = data.evaluation()
    assert key == doc["evaluation"]
    np.testing.assert_array_equal(held, doc["held"]["x"])
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    row = controls(read())
    b.fresh.write(PATH, row)
    print(digest(row))
