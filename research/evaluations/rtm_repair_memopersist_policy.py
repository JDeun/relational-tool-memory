"""R7933. Freeze the new-panel predictions with the original trained readers."""

import numpy as np
import rtm_repair_memoparallel_policy as base

METHODS, RATES = base.METHODS, base.RATES
_STATE = tuple(name.replace(" ", "") + "_" for name in METHODS[:7])


def _capture(current, frozen):
    """Supply the historical training diagnostics required by R7921."""
    if any(k in current for k in ("loss", "trainError", "trainTime")):
        raise ValueError("Unexpected training on the confirmation panel")
    np.testing.assert_array_equal(current["params"], frozen["params"], err_msg="params")
    weights = {k for k in current if k.startswith(_STATE)}
    if weights != {k for k in frozen if k.startswith(_STATE)}:
        raise ValueError("Changed reader state fields")
    for k in weights:
        np.testing.assert_array_equal(current[k], frozen[k], err_msg=k)
    return {**current, "loss": frozen["loss"], "trainError": frozen["trainError"]}


def policy(d, raw, training, frozen, reference=None):
    for k in ("trainKey", "trainTrust", "trainMass", "profiles"):
        np.testing.assert_array_equal(d[k], training[k], err_msg=k)
    captures = [_capture(r, prior) for r, prior in zip(raw, frozen, strict=True)]
    result = base.policy(d, captures)
    if reference is not None:
        np.testing.assert_array_equal(result["coef"], reference["coef"], err_msg="coef")
    return result


def report():
    import rtm_repair_memopersist_data as src

    pins, load = src.PINS, src.io.load
    sources = [7918, 7919, 7920]
    training = load(base.src.DEST, pins[7918])
    frozen = [
        load(base.src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7919)
    ]
    reference = None
    if 7921 in pins:
        sources.append(7921)
        reference = load(base.DEST, pins[7921])
    d = load(src.DEST, pins[7930])
    raw = [load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7931)]
    return {
        "run": 7933,
        "registration": src.REG,
        "sources": [pins[n] for n in (*sources, 7930, 7931, 7932)],
        "methods": METHODS,
        "profiles": base.src.TRUST.tolist(),
        "layout": "Confirmation tools only. Model, trust profile, tool, temporal order, earlier and recent observed versions, readout. The seven trained readers and ridge training inputs are frozen.",
    }, policy(d, raw, training, frozen, reference)


if __name__ == "__main__":
    import rtm_repair_memopersist_data as src

    src.io.save(src.file(7933, "policy"), *report())
