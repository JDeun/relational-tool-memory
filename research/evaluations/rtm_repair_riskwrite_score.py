"""R6873. Integrate target-setting risk only after checking both model archives."""

import numpy as np
import rtm_repair_riskwrite_data as src
import rtm_repair_riskwrite_inputs as inputs
from rtm_repair_poolrisk_score import measure

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6873, "score")
LOCK = "872dc5e0e18e9053d4402b9ce5426c7053b4f3c5054615a68a68039a5e291056"
COMMIT = "42c28c6d482d6d3b812d726bfd1e7f5da8fdd4a4"


def integrate(a, features, selection, priv, table):
    answers = selection["answers"]
    if answers.shape != (2, 128, 3, 2, 12, 8, 2) or features["probe"].shape != (
        2,
        2,
        128,
        8,
    ):
        raise ValueError("Wrong score axes")
    probe = features["probe"].transpose(1, 2, 0, 3)
    np.testing.assert_array_equal(answers[:, :, :, :, 0], answers[:, :, :, :, 11])
    for k in (1, 2):
        np.testing.assert_array_equal(answers[:, :, 0, :, 9], answers[:, :, k, :, 9])
    values = []
    errors = []
    for k in range(3):
        # Only the corresponding target risk is scored for each contingent policy.
        y, err = measure(a, probe, answers[:, :, k], priv["truth"], priv["rho"], table)
        values.append(y[:, :, k])
        errors.append(err)
    rate = np.stack(values, axis=2)
    np.testing.assert_array_equal(rate[:, :, :, :, 0], rate[:, :, :, :, 11])
    return {
        "rate": rate,
        "risk": priv["rho"],
        "law": priv["truth"],
        "error": np.asarray(errors),
    }


def report():
    if PINS[6872] != LOCK:
        raise ValueError("Changed prediction table")
    audit = io.load(src.file(6874, "verify"), PINS[6874])
    if not audit["passed"]:
        raise ValueError("Missing independent replay")
    a = io.load(src.DEST, PINS[6868])
    test = io.load(src.INPUT, PINS[6869])
    original, private = src.generate()
    for k, v in original.items():
        np.testing.assert_array_equal(a[k], v)
    for k, v in inputs.report()[1].items():
        np.testing.assert_array_equal(test[k], v)
    _, table = inputs.pool.tools.library()
    frozen = io.load(src.file(6872, "policy"), LOCK)
    return {
        "run": 6873,
        "registration": REG,
        "sources": [PINS[n] for n in (6851, 6868, 6869, 6872, 6874)],
        "commit": COMMIT,
        "freeze": LOCK,
        "models": src.MODELS,
        "cases": src.CASES,
        "readers": src.READERS,
        "layout": "Unpurchased target return match by panel, environment, transfer, model, reader and task. Only the corresponding target-side receipts are used in each transfer. Error is a separate signed expectation check.",
    }, integrate(a, test, frozen, private, table)


if __name__ == "__main__":
    io.save(DEST, *report())
