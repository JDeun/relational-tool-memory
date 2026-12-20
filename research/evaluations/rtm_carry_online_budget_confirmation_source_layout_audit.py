"""R5644. Audit both live runs before evaluating temporal resolution transfer."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout_score as score
import rtm_carry_online_budget_confirmation_source_resolution as ref

prev, check, comparison = ref.prev, ref.check, ref.twins.shift.comparison
REG = "4275ee701489567a799a5d0f2bb47f65e56b3015"
LOCK = "2b6b986234dbc86ec41c1f055d09dd2652fc14642c046f8953c1478b5624158e"
RUNS = (
    "2bd26a6a0e300f74f9b0a51aaf28bdac28bff77278d12c9523fd4d4b8a673b42",
    "43f5cdad6d348e51b07a183b1a906b3247123a0ef322dc2611c71aab02435694",
)
DEST = check.ROOT / "rtm-autoresearch-5644-confirmation-source-layout-audit.json"
RAW = DEST.with_suffix(".npz")


def read(index):
    name = check.MODELS[index]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5642 + index}-confirmation-source-layout-{name}.json"
    )
    prev.verify(path, RUNS[index])
    doc = json.loads(path.read_text())
    if (
        doc["run"] != 5642 + index
        or doc["registration"] != REG
        or doc["backbone"] != name
        or doc["lengths"] != [32, 8, 8]
    ):
        raise ValueError("Misidentified trial")
    with np.load(path.with_suffix(".npz")) as f:
        data = {k: f[k] for k in f.files}
    for k in ("run", "registration", "source", "lengths"):
        np.testing.assert_array_equal(data[k], doc[k])
    np.testing.assert_array_equal(data["grid"], np.indices((33, 9, 9)).reshape(3, -1).T)
    np.testing.assert_array_equal(data["names"], score.ARMS)
    if str(data["name"]) != name:
        raise ValueError("Misidentified model")
    return doc, data


def logits(state, weights, i, arm):
    if arm in ("cut", "reset"):
        arm = "hidden"
    a = state @ weights[f"param_{i}_{arm}_3"] + weights[f"param_{i}_{arm}_4"]
    exp = np.exp(a[:, 1:] - a[:, 1:].max(axis=1, keepdims=True))
    return np.column_stack(
        [1 / (1 + np.exp(-a[:, 0])), exp / exp.sum(1, keepdims=True)]
    )


def audit(doc, v, meta, weights):
    if (
        doc["source"] != meta["raw"]
        or doc["live"]["revision"] != meta["live"]["revision"]
        or doc["live"]["ordinary"] != [6, 0]
    ):
        raise ValueError("Model, parameters or ordinary outputs changed")
    orig = np.asarray(doc["originalErrors"])
    if (
        orig.shape != (3, 6, 2)
        or not (abs(orig) <= 1e-8).all()
        or len(doc["correction"]) != 3
    ):
        raise ValueError("Old predictions changed")
    for part in ("cache", "full", "off"):
        for scale, eps in (("Raw", 1e-8), ("Normalized", 1e-7)):
            if not all(abs(x) <= eps for x in doc["live"][part + scale].values()):
                raise ValueError("Invalid frozen read")
    for i, record in enumerate(doc["correction"]):
        p = v[f"predictions_{i}"]
        states = v[f"states_{i}"]
        if (
            p.shape != (6, 2673, 4)
            or states.shape != (6, 2673, 8)
            or not (np.isfinite(states).all() and np.isfinite(p).all())
        ):
            raise ValueError("Missing states or predictions")
        for k, arm in enumerate(score.ARMS):
            np.testing.assert_allclose(
                logits(states[k], weights, i, arm), p[k], atol=1e-12, rtol=0
            )
        if (
            not all(abs(x) < 1e-8 for x in record["errors"].values())
            or not record["changed"] > 1e-10
        ):
            raise ValueError("Recovery failed")
        base = f"audit_{i}_"
        ids = v[base + "ids"]
        np.testing.assert_array_equal(ids, np.linspace(0, 2672, 32).astype(int))
        for tag in ("clean", "restore", "corrupt", "retract"):
            s = v[base + tag + "States"]
            np.testing.assert_allclose(
                logits(s[-1], weights, i, "hidden"), v[base + tag], atol=1e-12, rtol=0
            )
            if tag in ("clean", "restore"):
                np.testing.assert_allclose(s[-1], states[0, ids], atol=1e-8, rtol=0)
                np.testing.assert_allclose(v[base + tag], p[0, ids], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(
            v[base + "retractStates"][0], v[base + "retractStates"][1]
        )
        np.testing.assert_allclose(
            v[base + "cleanStates"], v[base + "restoreStates"], atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            np.max(np.abs(v[base + "clean"] - v[base + "corrupt"])),
            record["changed"],
            atol=1e-12,
            rtol=0,
        )
    return {
        "oldMax": float(orig.max()),
        "replayMax": max(max(t["errors"].values()) for t in doc["correction"]),
        "ordinary": doc["live"]["ordinary"],
    }


def forecasts(x):
    return np.stack([x[f"predictions_{i}"] for i in range(3)])


def report():
    prev.verify(ref.DEST, LOCK)
    source, data = check.load(0)
    doc = {
        "run": 5644,
        "registration": REG,
        "source": LOCK,
        "runs": RUNS,
        "cost": float(data["cost"]),
    }
    raw = {
        "run": 5644,
        "registration": REG,
        "arms": score.ARMS,
        "fields": score.FIELDS,
        "layouts": score.LAYOUTS,
        "laws": score.LAWS,
    }
    with np.load(ref.RAW) as base:
        np.testing.assert_array_equal(base["rows"], ref.split.grid())
        np.testing.assert_array_equal(base["q"][0], data["q"])
        for i in range(3):
            np.testing.assert_array_equal(
                base["q"][i + 1], check.policy.controls(data, i)[0]
            )
        for j, name in enumerate(check.MODELS):
            meta, weights = comparison.read(j)
            check.audit(meta, source["raw"], weights)
            record, v = read(j)
            info = audit(record, v, meta, weights)
            d, r = score.evaluate(
                base["truth"],
                base["rows"],
                base["q"],
                float(data["cost"]),
                forecasts(weights),
                forecasts(v),
                base["scores"],
            )
            doc[name] = {**d, "audit": info}
            raw.update({name + "_" + key: value for key, value in r.items()})
    for k in ("reference", "ignore"):
        np.testing.assert_array_equal(raw["qwen_" + k], raw["gemma_" + k])
    for k in (2, 3):
        np.testing.assert_allclose(
            raw["qwen_scores"][:, :, :, k],
            raw["gemma_scores"][:, :, :, k],
            atol=1e-12,
            rtol=0,
        )
    for k in ("transfer", "unique"):
        doc[k] = all(doc[name][k] for name in check.MODELS)
    return doc, raw


def save(doc, raw):
    prev.old.check_arrays(RAW, raw)
    doc["raw"] = check.sha(RAW)
    buf = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(buf)
    if DEST.read_text() != buf:
        raise ValueError("Different replay")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
