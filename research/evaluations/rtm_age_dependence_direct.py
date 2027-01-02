"""R1074. Learn a dependence-based adjustment to consumed-slot odds."""

import numpy as np
import rtm_age_active_direct as old
import rtm_age_dependence as data
import torch

b, root, digest = data.b, data.root, data.digest
fit = old.fit
PATH = root / "rtm-autoresearch-1074-forecasts.json.gz"


def hide_fault(x):
    z = np.asarray(x).reshape(-1, 64, 2, 4, 2)
    hidden = (z + z[..., [3, 2, 1, 0], :]) / 2
    for group in ([0, 3], [1, 2]):
        np.testing.assert_allclose(
            z[..., group, :].sum(-2), hidden[..., group, :].sum(-2), rtol=0, atol=1e-12
        )
    return hidden.reshape(-1, 64, 16)


def predict(rows, s):
    z = fit.masses(torch.tensor(rows, dtype=torch.float64))
    v = torch.tensor(s, dtype=torch.float64).reshape(-1)
    assert len(v) == len(z) == 12288 and v.isfinite().all() and v.abs().max() <= 1
    return old.split(fit.combine(z, v).numpy())


def prepare():
    source = b.fresh.read(data.PATH)
    assert digest(source) == data.LOCK and set(source["held"]) == {"x"}
    assert source["source"] == data.full.LOCK
    rows = source["held"]["x"]
    predictions = {}
    for mode in ("linear", "bilinear", "reverse", "hidden"):
        train = source
        if mode == "hidden":
            train = source | {
                name: source[name] | {"x": hide_fault(source[name]["x"]).tolist()}
                for name in ("train", "held")
            }
        reverse = mode == "reverse"
        fn = old.model.linear if mode == "linear" else old.model.bilinear

        def call(m, d, w, read=fn):
            return read(m, d, w).sigmoid() - 0.5

        w, loss = fit.fit(train, call, "cpu", reverse, task=True)
        m, d, z = fit.inputs(train["held"]["x"], "cpu", reverse)
        s = call(m, d, w)
        assert w.norm() > 0 and w.isfinite().all() and not s[::64].any()
        assert not call(m, torch.zeros_like(d), w).any()
        assert not call(m, d, torch.zeros_like(w)).any()
        p = predict(rows, s.numpy())
        np.testing.assert_allclose(
            fit.combine(z, s).numpy(),
            np.concatenate([p[k].ravel() for k in ("pairs", "mixed")]),
            atol=2e-6,
            rtol=0,
        )
        predictions["slot_" + mode] = {
            "s": s.tolist(),
            "matrix": w.tolist(),
            "loss": loss,
            **{k: v.tolist() for k, v in p.items()},
        }
    return {"run": 1074, "source": data.LOCK, "outputs": predictions}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
