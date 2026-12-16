"""R832. Separate receipt availability, learned selection and additional verification."""

import json

import numpy as np
import rtm_pair_replication_audit as audit

study, ROOT = audit.study, audit.ROOT
CONDITIONS = {"original": [0], "one": [1, 2], "swapped": [3], "all": [0, 1, 2, 3]}
TIMES = {"first": slice(1), "later": slice(1, 8), "eight": slice(8)}


def losses(v):
    prefix = f"rtm-autoresearch-{v}"
    proof = study.b.fresh.read(ROOT / f"{prefix}-probe-evidence.json.gz")
    ref = json.loads((ROOT / f"{prefix}-forecast-commitment.json").read_bytes())
    s = proof["sealed"]
    assert study.digest(s) == proof["seal"] == ref["commitment"]
    with audit.rep.activate(v):
        y = study.run.outcomes(proof)[:, None, :8]
    p = s["predictions"]
    errors = (np.asarray(p["checked"]) - y[..., None]) ** 2
    flags = np.array(s["flags"])
    np.testing.assert_array_equal(flags.sum(-1), np.broadcast_to([2, 1, 1, 0], (32, 4)))
    weights = np.array(s["actions"]["qwen-2b"]["internal"])
    values = {k: (np.asarray(p[k]) - y) ** 2 for k in ("none", "both")}
    values["uniform"] = errors.mean(-1)
    values["internal"] = study.check.mix(errors, weights)
    report = json.loads((ROOT / f"{prefix}-probe.json").read_bytes())["models"]["qwen-2b"]
    for k, value in values.items():
        assert abs(value.mean() - report["scores"][k]["early"]) < 1e-12
    return values


def contrast(values, a, b):
    blocks = (values[a] - values[b]).reshape(4, 4, 8, -1).mean((2, 3))
    return {"gain": float(blocks.mean()), "bounds": audit.bootstrap(blocks)}


def decompose(rows, indices, time):
    values = {k: np.stack([s[k][:, indices, time] for s in rows]) for k in rows[0]}
    result = {"brier": {k: float(v.mean()) for k, v in values.items()}}
    for k, a, b in (
        ("firstReceipt", "none", "uniform"),
        ("secondReceipt", "uniform", "both"),
        ("selection", "uniform", "internal"),
        ("twoReceipts", "none", "both"),
    ):
        result[k] = contrast(values, a, b)
    assert (
        abs(result["firstReceipt"]["gain"] + result["secondReceipt"]["gain"] - result["twoReceipts"]["gain"]) < 1e-12
    )
    return result


if __name__ == "__main__":
    rows = [losses(v) for v in audit.rep.families]
    table = {k: {t: decompose(rows, cols, sl) for t, sl in TIMES.items()} for k, cols in CONDITIONS.items()}
    study.b.decoder.print_report({"run": 832, "exploratory": True, "newTargets": 0, "conditions": table})
