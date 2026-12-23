"""R8524. Recount held-out outcomes and audit frozen-model writes and recovery."""

import numpy as np
import rtm_repair_memodaycontext_data as data
from rtm_repair_memodaycontext_recount import check


def audit(raw, orders, prediction, *, sample=None):
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Nonfinite capture")
    h = raw["h"].astype(np.float64)
    width = h.shape[-1]
    if h.shape != (384, width) or raw["final"].shape != h.shape:
        raise ValueError("Unexpected features")
    x = h[128:] - h[:128].mean(0)
    x /= np.sqrt(np.maximum((x * x).mean(1, keepdims=True), 1e-12))
    counts = np.array([24 * width + 33] * 3 + [16 * width + 33])
    np.testing.assert_array_equal(raw["params"], np.tile(counts, (3, 1)))
    if sample is None:
        sample = np.arange(120) * 8192 // 120
    np.testing.assert_array_equal(raw["sample"], sample)
    expected = raw["logits"][:, :2].reshape(3, 2, 8192, 8)[:, :, sample]
    if (
        raw["live"].shape != (3, 2, 120, 8)
        or raw["norm"].shape != (3, 2, 120)
        or (raw["norm"] <= 0).any()
    ):
        raise ValueError("Invalid native interventions")
    live = np.max(np.abs(expected - raw["live"]), axis=(2, 3))
    gen = raw["general"]
    if gen.shape != (3, 120, 4) or (gen[:, :, :2] < 0).any():
        raise ValueError("Invalid general controls")
    drift = gen[:, :, 0].max(1)
    if live.max() > 0.003 or drift.max() > 0.003:
        raise ValueError("Native mismatch or disabled drift")
    if raw["loss"].shape != (3, 4, 384) or (raw["seconds"] <= 0).any():
        raise ValueError("Incomplete fitting")
    gates = np.empty((3, 4, 256))
    for j in range(3):
        for k, arm in enumerate(data.ARMS[:4]):
            prefix = f"s{j}_{arm}_"
            bank = {
                name[len(prefix) :]: v
                for name, v in raw.items()
                if name.startswith(prefix)
            }
            if sum(v.size for v in bank.values()) != counts[k]:
                raise ValueError("Adapter size changed")
            a = np.tanh(x @ bank["gate_0_weight"].T + bank["gate_0_bias"])
            gates[j, k] = (a @ bank["gate_2_weight"].T + bank["gate_2_bias"])[:, 0]
    gate_error = np.max(np.abs(gates - raw["gate"]), axis=2)
    if gate_error.max() > 0.003:
        raise ValueError("Gate could not be reconstructed")
    weight = (1 / (1 + np.exp(-gates[:, 0])))[:, :, None, None]
    errors = []
    for source, key in (
        ("test", "code"),
        ("wrong", "wrongCode"),
        ("restored", "restoredCode"),
    ):
        a, b = np.eye(8)[orders[source].T]
        code = weight * a + (1 - weight) * b
        errors.append(np.abs(code - raw[key]).max(axis=(1, 2, 3)))
    if np.max(errors) > 0.003:
        raise ValueError("Invalid memory code")
    np.testing.assert_array_equal(raw["restoredCode"], raw["code"])
    np.testing.assert_array_equal(raw["restoredLogits"], raw["logits"][:, 0])
    np.testing.assert_array_equal(raw["restoredLogits"].argmax(-1), prediction[:, 0])
    np.testing.assert_array_equal(
        raw["logits"].argmax(-1), prediction[:, [0, 1, 2, 9, 10, 11, 12]]
    )
    for k, arm in ((0, 4), (3, 3)):
        choices = np.where(
            raw["gate"][:, k, :, None] >= 0, orders["test"][:, 0], orders["test"][:, 1]
        )
        np.testing.assert_array_equal(choices, prediction[:, arm])
    return {
        "nativeError": live,
        "gateError": gate_error,
        "codeError": np.stack(errors, 1),
        "disabled": drift,
        "forcedKL": gen[:, :, 1].mean(1),
        "forcedSwitch": (gen[:, :, 2] != gen[:, :, 3]).mean(1),
        "changed": (raw["wrongLogits"].argmax(-1) != prediction[:, 0]).sum((1, 2)),
        "recovered": (raw["restoredLogits"].argmax(-1) == prediction[:, 0]).sum((1, 2)),
        "extractDiff": (prediction[:, 4] != prediction[:, 0]).sum((1, 2)),
        "trainCost": raw["seconds"],
        "params": raw["params"],
    }


def report():
    public, orders, one, two, locked, grade = map(data.read, range(8518, 8524))
    pred = locked["prediction"]
    recount = check(public, orders, pred)
    np.testing.assert_allclose(
        recount, grade["rate"][:, [1, 0], :].transpose(1, 0, 2), atol=1e-13, rtol=0
    )
    valid = [audit(raw, orders, pred[j]) for j, raw in enumerate((one, two))]
    detail = {k: np.stack([v[k] for v in valid]) for k in valid[0]}
    return {
        "run": 8524,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8518, 8524)],
        "models": data.MODELS,
        "layout": "Recount overall and paired by model and arm. Other arrays use model and seed first. Changed counts differing decisions under one corrupted stored receipt, recovered counts agreement with pre-corruption prediction. Native errors by site, trained gates and fit times by internal/external/direct/binary. Forced general KL and token switch rates measure accidental activation. Exact code and logit restoration required.",
    }, dict(detail, recount=recount, adopt=np.array(grade["internal"].all()))


if __name__ == "__main__":
    data.io.save(data.file(8524, "verify"), *report())
