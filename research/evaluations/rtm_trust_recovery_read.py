"""R1332. Preserve the probability of a faulty inspection as rules recover."""

import numpy as np
import rtm_trust_protected_score as previous
import torch

p, b, s = previous.study, previous.b, previous.s
digest, root = p.digest, p.root
LOCK = "e7e2dc73ee134e62a92fc2df1b007d8f5ee5554d01a6260f4b7f92ee2a72fbbb"
PATH = root / "rtm-autoresearch-1332-recovery.json.gz"
PRIMARY = "relative"
MODES = (PRIMARY, "absolute", "cut", "both")


def gates(z):
    c, r = z[:, [1, 3]].sum(-1).T
    w = np.divide(c, c + r, out=np.zeros_like(c), where=c + r > 0)
    return {PRIMARY: w, "absolute": (1 - r).clip(0, 1), "cut": (c > r).astype(float)}


def variants(z, signal):
    signal = np.asarray(signal)
    x = p.mass(z, signal, "fault")
    for k, w in gates(z).items():
        assert w.shape == signal.shape and w.min() >= 0 and w.max() <= 1
        yield k, w[:, None, None] * x + (1 - w[:, None, None]) * z
    y = z.copy()
    y[:, 1] *= np.exp(16 * signal[:, None])
    before, after = (a[:, :2].sum((1, 2)) for a in (z, y))
    scale = np.divide(before, after, out=np.ones_like(after), where=after > 0)
    y[:, :2] *= scale[:, None, None]
    np.testing.assert_array_equal(y[:, 2:], z[:, 2:])
    yield "both", y


def read(z, signal):
    out = {}
    for mode, y in variants(z, signal):
        assert y.min() >= 0 and np.isfinite(y).all()
        np.testing.assert_allclose(y.sum((1, 2)), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[:, 2], z[:, 2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            y[:, :, 1] * z.sum(-1), z[:, :, 1] * y.sum(-1), rtol=0, atol=1e-12
        )
        out[mode] = {
            key: p.direct.split(a.clip(0, 1))
            for key, a in (
                ("active", y[:, 1:3].sum((1, 2))),
                ("tool", y[:, :, 1].sum(-1)),
            )
        }
    return out


def prepare():
    z, doc = p.inputs()
    prior = b.fresh.read(p.INTERNAL)
    extra = b.fresh.read(p.prev.PATH)
    assert digest(prior) == LOCK and digest(extra) == p.limit.SOURCE
    direct = {}
    for key, v in (doc["outputs"] | extra["outputs"]).items():
        for mode, forecast in read(z, v["signal"]).items():
            direct[key + "_recovery_" + mode] = p.pack(forecast)
    assert len(direct) == 40
    models = {}
    for m in s.MODELS:
        path = root / f"rtm-autoresearch-1056-{m}.json.gz"
        old = prior["models"][m]
        assert b.decoder.sha256_file(path) == old["sha256"]
        raw, meta = s.verify(m, b.fresh.read(path))
        assert meta["valid"] and meta["ordinary"]
        assert (
            p.error(p.read(z, raw["residual"], "fault"), old["outputs"]["fault"])
            < 1e-12
        )
        outputs = read(z, raw["residual"])
        checks = {}
        for k in ("currentOnly", "removed", "restored", "retracted"):
            replay = read(z, raw[k])
            checks[k] = max(
                p.error(v, outputs[mode] if k == "restored" else doc["base"])
                for mode, v in replay.items()
            )
        assert max(checks.values()) <= 1e-6
        models[m] = {
            "checks": checks,
            "ordinary": meta["ordinary"],
            "sha256": old["sha256"],
            "outputs": {k: p.pack(v) for k, v in outputs.items()},
        }
    return {"run": 1332, "source": LOCK, "direct": direct, "models": models}


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), {k: m["checks"] for k, m in doc["models"].items()})
