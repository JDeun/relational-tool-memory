"""R5636. Test a fixed reduction in the influence of old checks."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_strength as strength
import rtm_carry_online_budget_confirmation_source_transfer as shift

check = shift.check
REG = "fc0b512f171300854178fd49a9e4e3304763c19b"
LOCK = "d4e3ea6ab3a297f256ab933031c3376725bd6593a7da31deaeedc5030d0c8558"
DEST = check.ROOT / "rtm-autoresearch-5636-confirmation-source-attenuation.json"
RAW = DEST.with_suffix(".npz")
LAWS = ("original", "unseen")
GATES = ("improved", "unique")
CONTROLS = ("off", "preMLP", "direct", "fitted", "robust")


def qualify(values):
    if values.shape != (3, 2, 8, 3, 2):
        raise ValueError("Need seed law arm strength and both losses")
    full, half = values[:, :, 0, 0], values[:, :, 0, 1]
    better = (half < full).all((1, 2))
    controls = values[:, :, [shift.ARMS.index(k) for k in CONTROLS], 1]
    unique = better & (half[:, :, None] < controls).all((1, 2, 3))
    return np.stack([better, unique], axis=-1)


def compare(joints, data, v, archived):
    scores = [[], []]
    diagnostic = [[], []]
    for i in range(3):
        fitted, direct = check.policy.controls(data, i)
        p = [
            *v[f"predictions_{i}"][:, :, 0],
            direct[:, 0],
            shift.unseen.robust(data["grid"], fitted),
        ]
        for j, joint in enumerate(joints):
            result, info = zip(
                *(
                    strength.measure(joint, a, fitted, data["q"], float(data["cost"]))
                    for a in p
                ),
                strict=True,
            )
            scores[j].append(np.stack(result))
            diagnostic[j].append(np.stack(info))
    scores = list(map(np.stack, scores))
    diagnostic = list(map(np.stack, diagnostic))
    np.testing.assert_allclose(scores[1][:, :, 0], archived, rtol=0, atol=1e-12)
    panel = np.stack([x[:, :, :, 0, :2] for x in scores], axis=1)
    flags = qualify(panel)
    counts = dict(zip(GATES, flags.sum(0).tolist(), strict=True))
    doc = {
        "counts": counts,
        "improved": counts["improved"] == 3,
        "pass": counts["unique"] == 3,
    }
    raw = {"flags": flags}
    for name, s, c in zip(LAWS, scores, diagnostic, strict=True):
        doc[name] = {
            "mean": dict(zip(shift.ARMS, s.mean(0).tolist(), strict=True)),
            "diagnosticMean": dict(zip(shift.ARMS, c.mean(0).tolist(), strict=True)),
            "halfWins": (s[:, :, 1, :, :2] < s[:, :, 0, :, :2]).sum(0).tolist(),
        }
        raw[name + "_scores"] = s
        raw[name + "_diagnostics"] = c
    return doc, raw


def report():
    if (
        check.sha(shift.DEST) != LOCK
        or check.sha(shift.RAW) != json.loads(shift.DEST.read_text())["raw"]
    ):
        raise ValueError("Unknown transfer trial")
    src, data = check.load(0)
    if strength.FIELDS != shift.FIELDS:
        raise ValueError("Misaligned scores")
    doc = {
        "run": 5636,
        "source": LOCK,
        "registration": REG,
        "arms": shift.ARMS,
        "fields": strength.FIELDS,
        "lambdas": strength.LAMBDAS,
        "gates": GATES,
        "diagnostics": strength.CALIBRATION,
        "paths": {
            "original": ["mean", [], [16], [32]],
            "unseen": ["mean", *shift.unseen.TEST],
        },
        "axes": {
            "scores": "seed arm lambda path field",
            "diagnostics": "seed arm path field",
            "halfWins": "arm path (before check, including check cost). Number of seeds where 0.5 beats 1.0.",
            "diagnosticMean": "arm path field. Mean of per-seed oracle optima, not an implemented policy.",
        },
    }
    raw = {}
    with np.load(shift.RAW) as f:
        np.testing.assert_array_equal(f["grid"], data["grid"])
        for j, name in enumerate(check.MODELS):
            doc[name] = {}
            for method, (record, values) in zip(
                shift.METHODS,
                (check.load(j + 1), shift.comparison.read(j)),
                strict=True,
            ):
                check.audit(record, src["raw"], values)
                prefix = name + "_" + method + "_"
                info, metrics = compare(
                    (data["joint"], f["joint"]), data, values, f[prefix + "scores"]
                )
                doc[name][method] = info
                raw.update({prefix + k: v for k, v in metrics.items()})
    for key in ("improved", "pass"):
        doc[key] = all(doc[n]["distilled"][key] for n in check.MODELS)
    return doc, raw


def save(doc, raw):
    arrays = {
        "run": 5636,
        "registration": REG,
        "arms": shift.ARMS,
        "fields": strength.FIELDS,
        "lambdas": strength.LAMBDAS,
        "diagnostics": strength.CALIBRATION,
        "gates": GATES,
        **raw,
    }
    check_arrays(RAW, arrays)
    doc["raw"] = check.sha(RAW)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if data != DEST.read_text():
        raise ValueError("Replay mismatch")
    print(check.sha(DEST))


def check_arrays(path, arrays):
    if not path.exists():
        with path.open("xb") as fp:
            np.savez_compressed(fp, **arrays)
    with np.load(path) as f:
        if set(f.files) != set(arrays):
            raise ValueError("Missing results")
        for k, v in arrays.items():
            np.testing.assert_array_equal(f[k], v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
