"""R1142–43. Preserve the direction of the observed update to event odds."""

import argparse
import json

import numpy as np
import rtm_age_internal as trial
import torch

direct, b, root = trial.direct, trial.b, trial.root
digest = direct.digest
MODELS = trial.MODELS


def archive(model):
    suffix = "1142" if model is None else "1143-" + model
    return root / f"rtm-autoresearch-{suffix}-forecasts.json.gz"


def log_change(x):
    pair = np.asarray(x).reshape(-1, 2, 4, 2) * 2
    assert pair.min() >= 0
    np.testing.assert_allclose(pair.sum((-2, -1)), 1.0, rtol=0, atol=1e-10)
    normal = pair[:, :, 0].sum(-1)
    event = pair[:, :, 1:].sum((-1, -2))
    active = np.all((event > 0) & (normal > 0), 1)
    log = np.zeros_like(normal, dtype=np.float64)
    log[active] = np.log(event[active]) - np.log(normal[active])
    return log[:, 1] - log[:, 0]


def limit(delta, s):
    s = np.asarray(s, dtype=float).ravel()
    assert s.shape == delta.shape and np.isfinite(s).all() and abs(s).max() <= 1
    h = delta / 16
    lo, hi = np.minimum(h, 0), np.maximum(h, 0)
    values = {
        "bounded": np.clip(s, -abs(h), abs(h)),
        "shrink": np.clip(s, -hi, -lo),
        "boost": np.clip(s, lo, hi),
    }
    for v in values.values():
        z = delta + 16 * v
        assert np.all(z * delta >= -1e-14) and np.all(abs(z) <= 2 * abs(delta) + 1e-12)
    return values


def load_model(model):
    raw = root / f"rtm-autoresearch-1041-{model}.json.gz"
    meta = json.loads((root / f"rtm-autoresearch-1041-{model}.json").read_bytes())
    assert b.decoder.sha256_file(raw) == meta["sha256"]
    x, valid = trial.verify(model, b.fresh.read(raw))
    assert valid["valid"] and meta["valid"]
    return x, meta


def prepare(model=None):
    doc = b.fresh.read(direct.data.PATH)
    assert digest(doc) == direct.SOURCE and set(doc["held"]) == {"x"}
    x = doc["held"]["x"]
    delta = log_change(x)
    assert len(delta) == 12288 and not delta[::64].any()
    ref = b.fresh.read(direct.PATH)
    assert digest(ref) == trial.FROZEN
    controls = {k: np.asarray(v["s"]).ravel() for k, v in ref["outputs"].items()}
    info = {
        "inputs": direct.SOURCE,
        "run": 1142 if not model else 1143,
        "direct": trial.FROZEN,
    }
    if model is not None:
        proof, meta = load_model(model)
        info["model"] = model
        info["sha256"] = meta["sha256"]
        controls = {model: proof["residual"]}
        for k in ("removed", "currentOnly", "retracted", "restored"):
            base = proof["residual"] if k == "restored" else np.zeros_like(delta)
            for mode, v in limit(delta, proof[k]).items():
                np.testing.assert_allclose(
                    v, limit(delta, base)[mode], rtol=0, atol=1e-6
                )
    outputs = {}
    costs = {}
    for k, s in controls.items():
        assert not s[::64].any()
        variants = limit(delta, s)
        if model is not None:
            variants["original"] = s
        for mode, v in variants.items():
            name = k + "_" + mode
            outputs[name] = {key: a.tolist() for key, a in direct.predict(x, v).items()}
            costs[name] = {}
            for label, mask in (
                ("all", np.ones_like(delta, dtype=bool)),
                ("weak", abs(delta) < np.log(2.0)),
            ):
                costs[name][label] = {
                    "n": int(mask.sum()),
                    "changed": int((abs(s - v)[mask] > 1e-12).sum()),
                    "before": float(abs(16 * s[mask]).mean()),
                    "after": float(abs(16 * v[mask]).mean()),
                }
    return info | {"outputs": outputs, "costs": costs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    m = parser.parse_args().model
    path = archive(m)
    assert not path.exists()
    doc = prepare(m)
    b.fresh.write(path, doc)
    print(m, digest(doc))
