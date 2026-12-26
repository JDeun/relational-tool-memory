"""R1295. Direct controls for an intervention-dependent output log-odds correction."""

from time import perf_counter

import numpy as np
import rtm_trust_library_inputs as data
import rtm_trust_library_train as train
import torch

fit, model = train.fit, data.old.model
b, digest, root = data.b, data.digest, data.old.root
PATH = root / "rtm-autoresearch-1295-direct.json.gz"


def inputs():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == train.DIGEST and doc["source"] == data.LOCK
    return doc


def predict(rows, signal):
    z = fit.masses(torch.tensor(rows, dtype=torch.float64).reshape(-1, 16))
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
    ref = data.lib.score.forecasts(data.lib.score.frozen())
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
        outputs["write_" + name] = {
            "matrix": w.tolist(),
            "loss": loss,
            "s": s.tolist(),
            **{k: v.tolist() for k, v in p.items()},
        }
    return {"run": 1295, "source": train.DIGEST, "outputs": outputs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = perf_counter()
    doc = prepare()
    print("total", perf_counter() - start)
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc))
    rows = inputs()["held"]["x"]
    for k, v in doc["outputs"].items():
        fn = model.linear if k == "write_linear" else model.bilinear
        m, d, _ = fit.inputs(rows, "cpu", k == "write_reverse")
        w = torch.tensor(v["matrix"], dtype=torch.float32)
        z = fit.masses(torch.tensor(rows, dtype=torch.float64).reshape(-1, 16))
        times = []
        for _ in range(21):
            start = perf_counter()
            s = fn(m, d, w).sigmoid() - 0.5
            pred = fit.combine(z, s.double())
            times.append(perf_counter() - start)
        np.testing.assert_array_equal(s.numpy(), v["s"])
        np.testing.assert_array_equal(
            pred.numpy(), np.concatenate([np.ravel(v[q]) for q in ("pairs", "mixed")])
        )
        print(k, np.median(times[1:]), max(abs(s.numpy())))
