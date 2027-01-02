"""R1321-22. Apply a fixed active signal without overwriting a competing explanation."""

import argparse

import numpy as np
import rtm_age_active_limit as limit
import torch

prev, b, root = limit.prior, limit.b, limit.root
posterior, direct, digest = prev.earlier, prev.direct, prev.digest
PATH = root / "rtm-autoresearch-1321-protected.json.gz"
INTERNAL = root / "rtm-autoresearch-1322-protected.json.gz"
MODES = ("fault", "change", "negative")


def mass(z, signal, mode):
    assert z.shape == (len(signal), 4, 2) and signal.ndim == 1
    assert z.min() >= 0 and np.isfinite(signal).all() and np.abs(signal).max() <= 1
    assert mode in (*MODES, "standard")
    n = len(signal)
    keep = np.zeros((n, 4), bool)
    if mode == "change":
        keep[:, 1] = True
    elif mode == "fault":
        keep[:, 2] = True
    elif mode == "negative":
        keep[:, 2] = signal < 0
    scaled = z.copy()
    scaled[:, 1:3] *= np.exp(16 * signal)[:, None, None]

    def remaining(x):
        return np.where(keep[:, :, None], 0, x).sum((1, 2))

    before, total = remaining(z), remaining(scaled)
    factor = np.divide(before, total, out=np.ones(n), where=total > 0)
    out = np.where(keep[:, :, None], z, scaled * factor[:, None, None])
    np.testing.assert_array_equal(z[keep], out[keep])
    np.testing.assert_allclose(out.sum((1, 2)), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(z[signal == 0], out[signal == 0], rtol=0, atol=1e-12)
    return out


def read(z, signal, mode):
    x = mass(z, np.asarray(signal), mode)
    return {
        k: direct.split(p.clip(0, 1))
        for k, p in (("tool", x[:, :, 1].sum(1)), ("active", x[:, 1:3].sum((1, 2))))
    }


def error(a, c):
    return max(
        float(np.max(abs(np.asarray(a[l][k]) - c[l][k])))
        for l in ("active", "tool")
        for k in ("pairs", "mixed")
    )


def pack(pred):
    return {
        name: {k: v.tolist() for k, v in panel.items()} for name, panel in pred.items()
    }


def inputs():
    z = np.asarray(direct.inputs()["held"]["x"]).reshape(-1, 2, 4, 2)[:, 1] * 2
    archive = b.fresh.read(direct.PATH)
    assert digest(archive) == posterior.FROZEN
    return z, archive


def prepare():
    z, archive = inputs()
    extra = b.fresh.read(prev.PATH)
    assert digest(extra) == limit.SOURCE
    checks = {}
    pred = {}
    for k, v in (archive["outputs"] | extra["outputs"]).items():
        s = np.asarray(v["signal"])
        checks[k] = error(read(z, s, "standard"), v)
        assert checks[k] < 1e-12
        for mode in MODES:
            pred[k + "_" + mode] = pack(read(z, s, mode))
    assert len(pred) == 30
    return {"run": 1321, "source": limit.SOURCE, "checks": checks, "outputs": pred}


def internal():
    z, archive = inputs()
    results = {}
    for k in posterior.MODELS:
        proof = root / f"rtm-autoresearch-1056-{k}.json.gz"
        x, meta = posterior.verify(k, b.fresh.read(proof))
        assert meta["valid"]
        base = read(z, x["residual"], "standard")
        assert (
            error(base, direct.predict(direct.inputs()["held"]["x"], x["residual"]))
            < 1e-12
        )
        outputs = {"standard": pack(base)}
        checks = {}
        for mode in MODES:
            pred = read(z, x["residual"], mode)
            for control in ("removed", "retracted", "currentOnly", "restored"):
                expected = pred if control == "restored" else archive["base"]
                checks[mode + "_" + control] = error(
                    read(z, x[control], mode), expected
                )
            outputs[mode] = pack(pred)
        assert max(checks.values()) <= 1e-6
        results[k] = {
            "sha256": b.decoder.sha256_file(proof),
            "checks": checks,
            "outputs": outputs,
        }
    return {"run": 1322, "source": posterior.FROZEN, "models": results}


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--internal", action="store_true")
    doc, path = (internal(), INTERNAL) if p.parse_args().internal else (prepare(), PATH)
    if not path.exists():
        b.fresh.write(path, doc)
    assert b.fresh.read(path) == doc
    print(digest(doc))
