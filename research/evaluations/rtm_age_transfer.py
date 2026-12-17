"""R1144–45. Transfer a frozen occurrence-odds correction across priors."""

import argparse
import json

import numpy as np
import rtm_age_bound as prior
import torch

b, direct, digest, root = prior.b, prior.direct, prior.digest, prior.root
data = direct.data


def archive(model):
    suffix = "1144" if model is None else "1145-" + model
    return root / f"rtm-autoresearch-{suffix}-forecasts.json.gz"


def transport(rows, rate):
    x = np.asarray(rows, dtype=float)
    assert 0 < rate < 1 and x.shape[-1] == 16 and x.min() >= 0
    pair = 2 * x.reshape(*x.shape[:-1], 2, 4, 2)
    np.testing.assert_allclose(pair.sum((-2, -1)), 1, atol=1e-10, rtol=0)
    f = pair[..., 0, 1:, :].sum((-1, -2))
    assert (f < 1).all()
    pair[..., 0, :] *= ((1 - rate * f) / (1 - f))[..., None, None]
    pair[..., 1:, :] *= rate
    pair /= pair.sum((-1, -2), keepdims=True)
    return pair.reshape(x.shape) / 2


def inputs():
    fixed = b.fresh.read(data.PATH)
    assert digest(fixed) == direct.SOURCE and set(fixed["held"]) == {"x"}
    rows = np.asarray(fixed["held"]["x"])
    info = json.loads((root / "rtm-autoresearch-1038-prevalence.json").read_bytes())
    ref = b.fresh.read(data.freq.PATH)
    assert digest(ref) == info["forecasts"]
    c = ref["low"] / ref["high"]
    new = transport(rows, c)
    f = rows.reshape(-1, 64, 2, 4, 2)[:, :, 0, 1:].sum((-1, -2)) * 2
    np.testing.assert_allclose(f, np.broadcast_to(f[0], f.shape), atol=1e-12, rtol=0)
    assert abs(f[0, -1] - ref["high"]) < 1e-12
    z = 2 * rows.reshape(-1, 64, 2, 4, 2)[:, :, 1]
    rebuilt = data.encode(data.freq.adjust(z, f[0], ref["low"]), c * f[0])
    err = float(abs(new - rebuilt).max())
    assert err < 1e-10
    np.testing.assert_allclose(
        prior.log_change(rows), prior.log_change(new), atol=1e-10, rtol=0
    )
    base = direct.predict(new, np.zeros(12288))
    diff = max(
        float(abs(p - ref["outputs"][k]["low_learned"]).max()) for k, p in base.items()
    )
    assert diff < 1e-10
    return (
        rows,
        new,
        base,
        {
            "rate": c,
            "massError": err,
            "offError": diff,
            "prevalence": info["forecasts"],
        },
    )


def reread(name, control, rows):
    sense = direct.model.linear if name == "time_linear" else direct.model.bilinear
    m, d, _ = direct.fit.inputs(rows, "cpu", name == "time_reverse")
    w = torch.tensor(control["matrix"], dtype=m.dtype)
    return (sense(m, d, w).sigmoid() - 0.5).numpy()


def prepare(model=None):
    rows, new, base, info = inputs()
    ref = b.fresh.read(direct.PATH)
    assert digest(ref) == prior.trial.FROZEN
    signals = {}
    if model:
        proof, meta = prior.load_model(model)
        info.update(model=model, sha256=meta["sha256"])
        signals[model + "_transfer"] = proof["residual"]
        pred = direct.predict(new, proof["residual"])
        for name in ("currentOnly", "removed", "retracted", "restored"):
            other = direct.predict(new, proof[name])
            cmp = pred if name == "restored" else base
            info[name] = max(float(abs(p - cmp[k]).max()) for k, p in other.items())
            assert info[name] <= 1e-6
    else:
        for name, control in ref["outputs"].items():
            s = np.array(control["s"])
            np.testing.assert_array_equal(reread(name, control, rows), s)
            signals[name + "_transfer"] = s
            signals[name + "_reread"] = reread(name, control, new)
    outputs = {}
    for name, s in signals.items():
        assert s.shape == (12288,) and not s[::64].any()
        outputs[name] = {k: v.tolist() for k, v in direct.predict(new, s).items()}
    return info | {
        "run": 1145 if model else 1144,
        "inputs": direct.SOURCE,
        "direct": prior.trial.FROZEN,
        "outputs": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=prior.MODELS)
    model = parser.parse_args().model
    path = archive(model)
    assert not path.exists()
    doc = prepare(model)
    b.fresh.write(path, doc)
    print(model, digest(doc), {k: v for k, v in doc.items() if k != "outputs"})
