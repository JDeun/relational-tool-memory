"""R1970. Apply frozen trust adjustments in proportion to observed fault recovery evidence."""

import numpy as np
import rtm_carry_probe_recovery_origin as origin
import torch

prior = origin.projection
study = prior.study
sha = origin.prev.b.decoder.sha256_file
PATH = study.PATH.with_name("rtm-autoresearch-1970-recovery.npz")
MODELS = study.transfer.models


def blend(p, h, r, lag):
    assert np.isfinite(r).all() and r.min() >= 0 and r.max() <= 1 + 1e-12
    assert not r[lag <= 0].any()
    result = p + np.minimum(1.0, r) * (h - p)
    np.testing.assert_array_equal(result[lag <= 0], p[lag <= 0])
    assert (result >= np.minimum(p, h) - 1e-12).all() and (
        result <= np.maximum(p, h) + 1e-12
    ).all()
    return result


def prepare():
    f, lag, source = prior.load(origin.LOCK)
    base, rates, old = study.study.load(study.limits.LOCK)
    np.testing.assert_array_equal(lag, old)
    names = study.study.trial.NAMES
    for k, p in zip(names, base, strict=True):
        np.testing.assert_array_equal(f[k], p)
    keep = f["keep"]
    r = rates[names.index("faultEnded")]
    np.testing.assert_allclose(
        blend(keep, f["mask"], r, lag), f["faultEnded"], rtol=0, atol=1e-12
    )
    extra = {}
    for name in study.READERS:
        for mode in ("cause", "both", "outcome", "reverse"):
            key = name + "_" + mode
            extra["gate_" + key] = blend(keep, f[key], r, lag)
        for alt in ("changeEnded", "age"):
            extra[alt + "_" + name] = blend(
                keep, f[name + "_cause"], rates[names.index(alt)], lag
            )
    assert len(extra) == 30
    return {
        "source": np.array(origin.LOCK),
        "inputs": np.array(source),
        "baseline": np.array(study.limits.LOCK),
        "names": np.array(list(extra)),
        "p": np.stack(list(extra.values())),
        "lag": lag,
        "rate": r,
    }, f


def verify(doc):
    with np.load(PATH, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, _ = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    verify(doc)
    print(sha(PATH))
