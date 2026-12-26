"""R1180–81. Limit the contribution of evidence for changes that may have expired."""

import argparse

import numpy as np
import rtm_link_recall as recall
import torch

test = recall.test


def path(m):
    name = "1181-" + m if m else "1180"
    return test.root / f"rtm-autoresearch-{name}-persistence.json.gz"


def context(x):
    a = 2 * np.asarray(x).reshape(-1, 2, 4, 2)[:, 0]
    time = a[:, :, 1].sum(1)
    active = a[:, 1:3].sum((1, 2))
    event = active + a[:, 3].sum(1)
    h = np.divide(active, event, out=np.zeros_like(event), where=event > 0)
    assert np.all((0 <= h) & (h <= 1))
    return time, h


def forecast(x, s):
    both = test.direct.predict(x, s)
    return np.concatenate([both[k].ravel() for k in ("pairs", "mixed")])


def blend(time, h, p):
    return {
        "active": time + h * (p - time),
        "expired": time + (1 - h) * (p - time),
        "half": (time + p) / 2,
        "prior": time,
        "full": p,
    }


def prepare(m=None):
    doc = test.b.fresh.read(test.data.PATH)
    assert test.digest(doc) == test.direct.SOURCE and set(doc["held"]) == {"x"}
    x = doc["held"]["x"]
    time, h = context(x)
    off = forecast(x, np.zeros(12288))
    checks = {}
    if m:
        proof, meta = test.prior.load_model(m)
        key = meta["sha256"]
        forecasts = {m: forecast(x, proof["residual"])}
        for name in ("removed", "retracted", "currentOnly", "restored"):
            actual = blend(time, h, forecast(x, proof[name]))
            expected = blend(time, h, forecasts[m] if name == "restored" else off)
            checks[name] = max(
                float(abs(actual[k] - expected[k]).max()) for k in actual
            )
    else:
        raw = test.b.fresh.read(test.direct.PATH)
        key = test.digest(raw)
        assert key == test.prior.trial.FROZEN
        forecasts = {"off": off}
        for k, row in raw["outputs"].items():
            p = forecast(x, row["s"])
            np.testing.assert_array_equal(
                p,
                np.concatenate(
                    [np.asarray(row[t]).ravel() for t in ("pairs", "mixed")]
                ),
            )
            forecasts[k] = p
    out = {
        name + "_" + k: p
        for name, f in forecasts.items()
        for k, p in blend(time, h, f).items()
    }
    checks["first"] = max(float(abs(p[::64] - off[::64]).max()) for p in out.values())
    assert max(checks.values()) <= 1e-6
    assert all(v.min() >= -1e-12 and v.max() <= 1 + 1e-12 for v in out.values())
    return {
        "run": 1181 if m else 1180,
        "source": key,
        "input": test.direct.SOURCE,
        "model": m,
        "checks": checks,
        "persistence": h.tolist(),
        "outputs": {k: v.tolist() for k, v in out.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    model = parser.parse_args().model
    assert not path(model).exists()
    doc = prepare(model)
    test.b.fresh.write(path(model), doc)
    print(model, test.digest(doc), doc["checks"])
