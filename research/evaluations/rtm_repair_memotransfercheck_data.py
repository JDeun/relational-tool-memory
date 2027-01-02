"""R7966. Fit six allocation rules on the old panel only and lock a new panel."""

import numpy as np
import rtm_repair_memoseparate_data as baseline

io, PINS, MODELS, TRUST = baseline.io, baseline.PINS, baseline.MODELS, baseline.TRUST
REG = "b55da797190825972c819f291a1621c358aa4679"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotransfercheck-{label}.json"
    )


DEST = file(7966, "data")


def fit_allocators(d, z):
    from rtm_repair_memoseparatelearn_fit import _features, _training, _weights
    from rtm_repair_memoseparatelearn_policy import inputs

    m, v = inputs(d, z)
    i, j = np.indices((13, 13)).reshape(2, -1)
    ids = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    fitted = []
    for row, labels in zip(m, v, strict=True):
        design = _features(row[ids], i, j)
        mass, advantage = _training(labels[ids].astype(float), i, j)
        np.testing.assert_allclose(mass.sum(), 128, rtol=0, atol=1e-10)
        fitted.append(_weights(design.reshape(-1, 13), advantage.ravel(), mass.ravel()))
    weights = np.stack(fitted)
    if (
        weights.shape != (3, 2, 14)
        or not np.isfinite(weights).all()
        or weights[:, 1, 8:].any()
    ):
        raise ValueError("Unexpected assignment coefficients")
    return weights


def build(rows, fields, previous, training):
    import rtm_repair_memopersist_data as old
    from rtm_repair_memomasknum_data import capture
    from rtm_repair_memoprecise_data import materialize

    if len(fields) != 16 or len(set(fields)) != 16:
        raise ValueError("Expected 16 separate fields")
    d = capture(rows)
    d["groups"] = np.repeat(fields, 4)
    old.check_fresh(d["runs"], [(n, r["runs"]) for n, r in previous])
    for n, r in previous:
        for k in ("groups", "names"):
            if k in r and set(np.char.lower(r[k])).intersection(np.char.lower(d[k])):
                raise ValueError(f"Repeated {k} from R{n}")
    t = materialize(d["runs"])
    for kind in ("test", "repaired", "repairedCheck"):
        d[kind + "Key"] = t[kind + "Key"][..., :19].copy()
        d[kind + "Text"] = t[kind + "Text"]
    for k in ("trainKey", "trainMass", "trainTrust", "general", "profiles"):
        d[k] = training[k]
    for k in ("trainText", "testText"):
        if set(d["testText"].flat).intersection(training[k].flat):
            raise ValueError("Text overlap")
    for k in ("Text", "Key"):
        np.testing.assert_array_equal(d["repairedCheck" + k], d["repaired" + k])
    return d


def report():
    import rtm_repair_memocalc_data as calc
    import rtm_repair_memofield_data as field
    import rtm_repair_memomasknum_data as mask
    import rtm_repair_memopersist_data as prior
    import rtm_repair_memopick_data as pick
    import rtm_repair_memoprecise_data as numeric
    import rtm_repair_memorevise_data as rev
    import rtm_repair_memotransfercheck_first as first
    import rtm_repair_memotransfercheck_second as second

    training = io.load(baseline.DEST, PINS[7945])
    z = io.load(baseline.file(7948, "policy"), PINS[7948])
    weights = fit_allocators(training, z)
    panels = (
        (7804, field),
        (7822, calc),
        (7840, pick),
        (7858, rev),
        (7882, numeric),
        (7900, mask),
        (7930, prior),
    )
    previous = [(n, io.load(module.DEST, PINS[n])) for n, module in panels]
    d = build(
        (*first.pairs(), *second.pairs()),
        (*first.FIELDS, *second.FIELDS),
        previous,
        training,
    )
    return {
        "run": 7966,
        "registration": REG,
        "sources": [PINS[n] for n in [*(k for k, _ in panels), 7945, 7948]],
        "layout": "New 16 fields x four tool pairs. R7945 training arrays for ridge verification. Fix R7948 ridge and six weighted regressions fit only on R7945/48. Weights indexed by Qwen, Gemma and ridge, full or reduced, intercept plus thirteen raw slopes.",
    }, {**d, "weights": weights, "coef": z["coef"]}


if __name__ == "__main__":
    io.save(DEST, *report())
