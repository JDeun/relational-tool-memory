"""R5634. Compare the supervision change and audit the value of order."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_order as order
import rtm_carry_online_budget_confirmation_source_recheck as check

REG = "248c5adae8ad10873c2edb074cf48b0a7888b00c"
LOCKS = (
    "658a910b897b4c6a0702bbdfa2acff96f889add2884930f8b1b46c87c56613db",
    "f1c5c53065818731e7ee2e38ac9858f72672d0c62c7c834534278425c82f8c4a",
    "db64ddc3a7ba9f9bcd91f754bbae33409d36b9193c0bc0d1fba4f03bde6b8460",
)
DEST = check.ROOT / "rtm-autoresearch-5634-confirmation-source-order-audit.json"
RAW = DEST.with_suffix(".npz")


def read(i):
    name = check.MODELS[i]
    stem = f"rtm-autoresearch-{5632 + i}-confirmation-source-distilled-{name}"
    path = check.ROOT / (stem + ".json")
    if check.sha(path) != LOCKS[i + 1]:
        raise ValueError("Modified distillation summary")
    doc = json.loads(path.read_text())
    if (
        doc["run"] != 5632 + i
        or doc["registration"] != REG
        or doc["raw"] != check.sha(path.with_suffix(".npz"))
    ):
        raise ValueError("Unexpected archive")
    with np.load(path.with_suffix(".npz")) as data:
        if str(data["registration"]) != REG or int(data["run"]) != 5632 + i:
            raise ValueError("Misaligned forecasts")
        return doc, {k: data[k] for k in data.files}


def order_report(archive, data, summary):
    records = []
    for i in range(3):
        q, fitted = check.policy.controls(data, i)
        np.testing.assert_array_equal(q, summary["seeds"][i]["fit"])
        row = {}
        for key, pred in zip(
            check.ARMS, [*archive[f"predictions_{i}"], fitted], strict=True
        ):
            values = order.analyze(pred, data)
            for k in ("current", "timing"):
                if (
                    abs(values[k]["brier"] - summary["seeds"][i]["arms"][key][k])
                    > 1e-12
                ):
                    raise ArithmeticError("Inconsistent order decomposition")
            row[key] = values
        records.append(row)
    means = {
        arm: {
            k: {
                field: float(np.mean([r[arm][k][field] for r in records]))
                for field in (
                    "gain",
                    "bound",
                    "predictedVariance",
                    "alignment",
                    "residualExcess",
                )
            }
            for k in ("current", "timing", "noChange")
        }
        for arm in check.ARMS
    }
    return {"seeds": records, "means": means}


def paired(previous, updated):
    fields = ("current", "timing", "selectedWithCost", "gainVsNoProbe")
    delta = np.array(
        [
            [
                [b["arms"][arm][k] - a["arms"][arm][k] for k in fields]
                for arm in check.ARMS
            ]
            for a, b in zip(previous["seeds"], updated["seeds"], strict=True)
        ]
    )
    if delta.shape != (3, len(check.ARMS), len(fields)):
        raise ValueError("Expected three paired seeds")
    np.testing.assert_array_equal(delta[:, -1], 0)
    improved = bool((delta[:, 0, :2] < 0).all() and updated["primary"])
    return {
        "fields": fields,
        "distilledMinusOriginal": delta.tolist(),
        "improved": improved,
        "pass": improved and updated["pass"],
    }


def report():
    src, data = check.load(0)
    if check.sha(check.DEST) != LOCKS[0]:
        raise ValueError("Modified R5631 scores")
    prev = json.loads(check.DEST.read_text())
    if check.sha(check.RAW) != prev["raw"]:
        raise ValueError("Modified R5631 traces")
    doc = {
        "registration": REG,
        "run": 5634,
        "inputs": LOCKS,
        "arms": check.ARMS,
        "orderOracle": order.analyze(
            check.policy.direct(data["grid"], data["q"]), data
        ),
        "axes": {
            "paired": "seed arm field",
            "order": "seed arm outcome",
            "traces": "seed arm grid traceField",
        },
    }
    raw = {"grid": data["grid"]}
    for i, name in enumerate(check.MODELS):
        _, old = check.load(i + 1)
        meta, new = read(i)
        updated, traces = check.study_values(meta, new, data, src["raw"])
        raw[name] = traces
        doc[name] = {
            "updated": updated,
            "paired": paired(prev[name], updated),
            "originalOrder": order_report(old, data, prev[name]),
            "distilledOrder": order_report(new, data, updated),
        }
    for key in ("improved", "pass"):
        doc[key] = all(doc[name]["paired"][key] for name in check.MODELS)
    return doc, raw


def save(doc, raw):
    arrays = {
        "run": 5634,
        "registration": REG,
        "arms": check.ARMS,
        "fields": check.policy.TRACE_FIELDS,
        **raw,
    }
    if not RAW.exists():
        with RAW.open("xb") as fp:
            np.savez_compressed(fp, **arrays)
    with np.load(RAW) as f:
        if set(f.files) != set(arrays):
            raise ValueError("Missing traces")
        for k, v in arrays.items():
            np.testing.assert_array_equal(f[k], v)
    doc["raw"] = check.sha(RAW)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if data != DEST.read_text():
        raise ValueError("Changed results")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
