"""R1040. Freeze direct corrections to the learned timing prior."""

import json

import numpy as np
import rtm_age_fit as fit
import rtm_age_inputs as data
import rtm_pair_horizon_score as model
import torch

b, digest, root = data.b, data.digest, data.score.root
SOURCE = "394a2f80f0cdbe605aa98dced737de7a2f2c45b84186fb9b49f37ce688fd9e06"
PATH = root / "rtm-autoresearch-1040-forecasts.json.gz"


def inputs():
    doc = b.fresh.read(data.PATH)
    assert (
        digest(doc) == SOURCE
        and set(doc["held"]) == {"x"}
        and doc["source"] == data.score.SOURCE
    )
    held, key = data.held()
    assert doc["training"] == key
    np.testing.assert_array_equal(held, doc["held"]["x"])
    return doc


def predict(rows, signal):
    z = fit.masses(torch.tensor(rows, dtype=torch.float64))
    s = torch.tensor(signal, dtype=torch.float64).reshape(-1)
    assert len(s) == len(z) == 12288 and s.isfinite().all() and s.abs().max() <= 1
    p = fit.combine(z, s).numpy()
    assert np.all((0 <= p) & (p <= 1))
    return {
        "pairs": p[:8192].reshape(2, 4, 8, 2, 64),
        "mixed": p[8192:].reshape(4, 2, 8, 64),
    }


def prepare():
    doc = inputs()
    rows = doc["held"]["x"]
    base = predict(rows, np.zeros(12288))
    ref = data.score.forecasts(data.score.frozen())
    for k in base:
        np.testing.assert_allclose(base[k], ref[k]["age_both"], atol=1e-12, rtol=0)
    outputs = {}
    for name, fn, reverse in (
        ("linear", model.linear, False),
        ("bilinear", model.bilinear, False),
        ("reverse", model.bilinear, True),
    ):

        def call(m, d, w, read=fn):
            return read(m, d, w).sigmoid() - 0.5

        w, loss = fit.fit(doc, call, "cpu", reverse)
        m, d, z = fit.inputs(rows, "cpu", reverse)
        s = call(m, d, w)
        assert w.isfinite().all() and w.norm() > 0 and not s[::64].any()
        assert (
            not call(m, d, torch.zeros_like(w)).any()
            and not call(m, torch.zeros_like(d), w).any()
        )
        p = predict(rows, s.numpy())
        np.testing.assert_allclose(
            fit.combine(z, s).numpy(),
            np.concatenate([v.ravel() for v in p.values()]),
            rtol=0,
            atol=2e-6,
        )
        outputs["time_" + name] = {
            "matrix": w.tolist(),
            "loss": loss,
            "s": s.tolist(),
            **{k: v.tolist() for k, v in p.items()},
        }
    return {"run": 1040, "source": SOURCE, "outputs": outputs}


def controls():
    row = b.fresh.read(PATH)
    assert row == prepare()
    doc, added = data.freq.read()
    ref = json.loads((root / "rtm-autoresearch-1038-prevalence.json").read_bytes())
    assert digest(doc) == ref["forecasts"]
    for name, record in row["outputs"].items():
        for k in added:
            added[k][name] = np.array(record[k])
    return added, digest(row)


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    row = prepare()
    b.fresh.write(PATH, row)
    print(digest(row))
