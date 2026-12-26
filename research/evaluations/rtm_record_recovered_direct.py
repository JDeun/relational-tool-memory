"""R1011. Test restored versus unchanged memory at a fixed width."""

import argparse

import numpy as np
import rtm_record_pair_score as score
import rtm_record_recovered as data
import rtm_record_recovered_fit as fit
import torch

direct, b, digest = score.direct, score.b, score.digest
PATH = direct.root / "rtm-autoresearch-1011-forecasts.json.gz"
DIGEST = "e739924374f778d7bfe4d43b4a9207aca6a012866c28b02cb8a231015758e08a"


def load():
    doc = b.fresh.read(data.PATH)
    assert digest(doc) == DIGEST and doc["source"] == direct.DIGEST
    src = direct.read()
    assert set(doc["held"]) == {"x"} and doc["order"] == src["order"]
    assert doc["train"]["y"] == src["train"]["y"]
    for split in ("train", "held"):
        x = np.asarray(doc[split]["x"])
        pair = 2 * x.reshape(*x.shape[:-1], 2, 4, 2)
        np.testing.assert_allclose(
            data.collapse(pair), src[split]["x"], atol=1e-10, rtol=0
        )
        assert np.max(pair[..., :5, :, 3, :]) < 1e-12
    return doc, src


def build():
    doc, old = load()
    records = {}
    for mode in ("recovered", "merged", "equal", "reverse", "linear"):
        func = direct.model.linear if mode == "linear" else direct.model.bilinear

        def fn(m, d, w, f=func):
            return f(m, d, w).sigmoid() - 0.5

        w, trace = fit.fit(doc, fn, "cpu", mode)
        mem, d, z = fit.inputs(doc["held"]["x"], "cpu", mode)
        assert not fn(mem, d, torch.zeros_like(w)).any()
        assert not fn(mem, torch.zeros_like(d), w).any()
        s = fn(mem, d, w).numpy()
        pred, a = direct.predict(old["held"]["x"], s)
        np.testing.assert_allclose(
            fit.basic.combine(z, torch.from_numpy(s)).numpy(),
            pred.ravel(),
            rtol=0,
            atol=2e-6,
        )
        records[mode] = {
            "loss": trace,
            "matrix": w.tolist(),
            "predictions": pred.tolist(),
            "discount": a.tolist(),
        }
    return {"run": 1011, "input": DIGEST, "outputs": records}


def report():
    row = b.fresh.read(PATH)
    assert row == build()
    _, key, p, w, y, phase = score.inputs()
    doc, _ = load()
    x = 2 * np.asarray(doc["held"]["x"])[..., 14:].sum(-1)
    for name, r in row["outputs"].items():
        p["state_" + name] = np.asarray(r["predictions"])
        w["state_" + name] = np.asarray(r["discount"])
    results = score.evaluate(p, w, y, phase, "state_recovered")
    return {
        "run": 1011,
        "input": DIGEST,
        "forecasts": digest(row),
        "prior": key,
        "newTargets": 0,
        "heldTargets": 8192,
        "returnedProbability": {
            k: float(x[phase == i].mean()) for i, k in enumerate(results["phases"])
        },
        **results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        assert not PATH.exists()
        row = build()
        b.fresh.write(PATH, row)
        print(digest(row))
    else:
        b.decoder.print_report(report())
