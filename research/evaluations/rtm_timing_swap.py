"""R1124–25. Separate correction direction, step size and recoverable score structure."""

import numpy as np
import rtm_cause_imitation as imitation
import rtm_timing_limit as guard
import torch

b, digest, trial = guard.b, guard.digest, guard.trial
LIMIT = "d53b221dbe04bba19a0eba8b91ea2a15d1fdaf550cb2e62764fa0927a8a7d8ca"
PAIR = "r1112_canonicalBilinear_both"
models = trial.replay.models


def key(m):
    return f"r1112_{m}_both"


def split(d):
    d = np.where(np.abs(d) > 1e-12, d, 0.0)
    return np.sign(d), np.abs(d)


def project(law, s, a):
    p = law[..., 1].sum(-1)
    move = np.clip(p + s * a, 0, 1)
    return guard.limit(law, move)[0]["direction"]


def swap(law, raw, bounded):
    p = law[..., 1].sum(-1)
    ds, da = split(raw[PAIR] - p)
    result = {}
    fixed = split(p - 0.5)[0]
    fixed[:, :, 0] = 0
    for k, s in (("outward", fixed), ("inward", -fixed)):
        result[k] = project(law, s, 1.0)
    for name, v in raw.items():
        s, a = split(v - p)
        np.testing.assert_allclose(
            project(law, s, a), bounded[name + "_direction"], rtol=0, atol=1e-12
        )
        assert not s[:, :, 0].any()
        result[name + "_full"] = project(law, s, 1.0)
        result[name + "_reverse"] = project(law, -s, 1.0)
        if any(m in name for m in models):
            result[name + "_sign"] = project(law, s, da)
            result[name + "_size"] = project(law, ds, a)
    assert len(result) == 22
    return result


def design(a, c):
    def rotate(x):
        z = imitation.unit(x)
        return np.stack([np.roll(z, -i, axis=-2) for i in range(3)], -3).reshape(
            *x.shape[:-2], 3, 6
        )

    left = rotate(a)
    delta = rotate(c) - left
    return (delta[..., None] * left[..., None, :]).reshape(*left.shape[:-1], 36)


def fit(law, reader, meta, bounded):
    update = trial.canonical.update
    a, c = update.fit.inputs(reader["sets"][4:], "cpu")
    a, c, u = update.orient(a, c)
    phi = design(a.double().numpy(), c.double().numpy()).reshape(3, 128, 64, 3, 36)
    assert not phi[:, :, 0].any()
    x = torch.from_numpy(law.reshape(-1, 3, 2))

    def forecast(signal):
        s = torch.from_numpy(signal.reshape(-1, 3))
        proposed = trial.orientation.oriented(x, s, u)
        return guard.limit(law, proposed)[0]["direction"]

    outputs, coeff = {}, {}
    for m in models:
        path = trial.root / f"rtm-autoresearch-993-{m}.json.gz"
        assert b.decoder.sha256_file(path) == meta[m]["sha256"]
        record = b.fresh.read(path)
        assert record["orientation"] == u.tolist()
        ref = b.fresh.read(trial.root / f"rtm-autoresearch-903-{m}.json.gz")["report"]
        s, valid, ordinary = trial.engine.validate(record, m, ref, run=993)
        assert valid and ordinary
        fitted, stats = imitation.fit(phi, s)
        assert max(row["rank"] for row in stats) <= 30
        residual = s - fitted
        np.testing.assert_allclose(
            forecast(fitted + residual),
            bounded[key(m) + "_direction"],
            atol=1e-12,
            rtol=0,
        )
        coeff[m] = stats
        outputs[key(m) + "_surrogate"] = forecast(fitted)
        outputs[key(m) + "_residual"] = forecast(residual)
    return outputs, coeff


def prepare():
    _, x = trial.read()
    law = x.numpy().reshape(*trial.replay.shape, 3, 2)
    p = law[..., 1].sum(-1)
    doc = b.fresh.read(guard.PATH)
    assert digest(doc) == LIMIT
    bounded = doc["predictions"]
    raw = {}
    for run, lock in guard.score.LOCKS.items():
        source = b.fresh.read(trial.archive(run))
        assert digest(source) == lock
        if run == 1112:
            proofs = source["proofs"]
        raw.update(
            {
                f"r{run}_{n}": np.asarray(v)
                for n, v in source["predictions"].items()
                if n.endswith("_both")
            }
        )
    reader = b.fresh.read(trial.replay.aligned.controls.bundle)
    assert digest(reader) == trial.replay.aligned.INPUT
    controls = swap(law, raw, bounded)
    other, stats = fit(law, reader, proofs, bounded)
    assert not controls.keys() & other.keys()
    outputs = controls | other
    for value in outputs.values():
        np.testing.assert_allclose(value[:, :, 0], p[:, :, 0], atol=1e-12, rtol=0)
    return {
        "runs": [1124, 1125],
        "guard": LIMIT,
        "training": stats,
        "predictions": {k: v.tolist() for k, v in outputs.items()},
    }


PATH = trial.archive(1124)
if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
    for m, rows in doc["training"].items():
        print(m, [(r["rank"], r["explained"]) for r in rows])
