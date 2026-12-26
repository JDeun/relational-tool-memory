"""R1268. Carry timing evidence between histories without consulting outcomes."""

import numpy as np
import rtm_trust_mixture_score as parent
import torch

study, seal, b = parent.study, parent.seal, parent.b
digest, root = study.digest, study.root
PATH = root / "rtm-autoresearch-1268-carry.json.gz"
SOURCE = "24201696e7356199ae28980a2fb4f14ce58972e6c6f95a4bc28de604a2e76a3d"
RATES = {"partial": 1 / 16, "quarter": 0.25, "reset": 1.0, "retain": 0.0}
READS = ("off", *study.bounds.REFERENCE, *seal.MODELS)


def orders():
    out = []
    for seed in range(126801, 126817):
        rng = np.random.default_rng(seed)
        a, b = rng.permutation(128), rng.permutation(128) + 128
        out.extend([np.r_[a, b], np.r_[b, a]])
    return np.array(out)


def weights(q, order, rate):
    assert 0 <= rate <= 1 and q.ndim == 2 and 0 < q.min() <= q.max() < 1
    assert sorted(order) == list(range(len(q)))
    result = np.empty_like(q, dtype=float)
    prefix = np.log(q) - np.log1p(-q)
    odds = 0.0
    for i in order:
        a = odds + prefix[i]
        result[i] = np.exp(-np.logaddexp(0.0, -a))
        if rate == 0:
            odds = a[-1]
        else:
            prior = (1 - rate) * result[i, -1] + rate * 0.5
            odds = np.log(prior) - np.log1p(-prior)
    return result


def sources():
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == SOURCE and doc["source"] == study.bounds.LOCK
    items, models, key = seal.load()
    assert key == doc["source"]

    def read(k):
        if k in models:
            return np.array(models[k]["predictions"])
        return np.array(
            [e["predictions"][k if k != "off" else "age_both"] for e in items]
        )

    arms = {k: np.array(v) for k, v in doc["arms"].items()}
    starts = {k: read(k) for k in READS}
    return items, starts, arms, np.array(doc["probD"])


def forecasts(q, starts, arms):
    assert q.shape == (256, 64)
    schedules = orders()
    assert schedules.shape == (32, 256)
    results = {}
    for name, r in RATES.items():
        series = np.stack([weights(q, o, r) for o in schedules]).reshape(32, 8, 32, 64)
        avg = series.mean(0)
        second = (series**2).mean(0)
        assert (second + 1e-12 >= avg**2).all()
        if name == "reset":
            np.testing.assert_allclose(avg.reshape(q.shape), q, rtol=0, atol=1e-12)
        outputs = {}
        for label, z in starts.items():
            d = arms["D" if label == "off" else "D_" + label]
            diff = d - z
            mean = z + avg * diff
            m2 = z**2 + 2 * z * avg * diff + second * diff**2
            if name == "reset" and label == "off":
                np.testing.assert_allclose(mean, arms["M"], rtol=0, atol=1e-10)
            raw = z + series * diff
            np.testing.assert_allclose(raw.mean(0), mean, rtol=0, atol=1e-12)
            np.testing.assert_allclose((raw**2).mean(0), m2, rtol=0, atol=1e-12)
            outputs[label] = np.stack([mean, m2], axis=-1).tolist()
        results[name] = {
            "weights": avg.tolist(),
            "seconds": second.tolist(),
            "outputs": outputs,
        }
    return {
        "run": 1268,
        "source": SOURCE,
        "orders": schedules.tolist(),
        "rows": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    _, z, arms, q = sources()
    doc = forecasts(q, z, arms)
    b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc))
