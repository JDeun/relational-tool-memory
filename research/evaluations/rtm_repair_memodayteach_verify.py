"""R8629. Rebuild historical transfer, opposed edits, and repaired native outputs."""

import numpy as np
import rtm_repair_memodayteach_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodayscope_math import _compare, _get
from rtm_repair_memodayscope_score import stack
from rtm_repair_memodayteach_cost import recount as costs
from rtm_repair_memodayteach_grade import recount
from rtm_repair_memodayteach_math import rebuild
from rtm_repair_memodayteach_recount import check
from rtm_repair_memodayteach_text import bank


def rms(a):
    return np.sqrt(np.maximum(1e-12, np.mean(a * a, axis=-1, keepdims=True)))


def mechanism(raw, ep, name):
    width = ep[name + "_center"].shape[1]
    h, f, b, g = (
        _get(raw, k, (256, width)) for k in ("h", "final", "other_h", "other_final")
    )

    def weight(key):
        return ep[name + "_" + key].astype(np.float64)

    def dot(x, y):
        return (y @ (x / rms(x)).T) / np.sqrt(width)

    r = weight("learned")[:, 0]
    oriented = r[:, 1] * weight("orientation")[:, None]
    pair = np.tanh(dot(h - b, r[:, 0]))
    single = np.tanh(dot(h - weight("single_mean_h"), weight("single")[:, 0]))
    linear = dot(f - g - weight("finalMean"), weight("linearF_v"))
    base = rms(h)[None] * oriented[:, None, :] * np.tanh(raw["student"])[..., None]
    delta = np.stack((base, -base), axis=1)
    pos = np.arange(120)
    p, o = pos * 256 // 120, pos % 32
    np.testing.assert_array_equal(raw["sample"], p * 32 + o)
    use = (raw["margin"] < 0).astype(np.int64)
    selected = ep["test"][o, use[:, p]]
    edits = weight("internal_v")[np.arange(3)[:, None], selected] * rms(h[p])
    expected = {
        "oldGate": single,
        "pairedGate": pair,
        "linear": linear,
        "delta": delta,
        "dayDelta": edits,
    }
    errors = {
        k + "Error": np.max(np.abs(_get(raw, k, v.shape) - v))
        for k, v in expected.items()
    }
    errors["linearFlips"] = np.count_nonzero((linear >= 0) != (raw["linear"] >= 0))
    for key, name_ in (
        ("logits", "margin"),
        ("hardLogits", "hardMargin"),
        ("pairedLogits", "pairedMargin"),
    ):
        x = raw[key]
        val = (x[:, 0, :, 0] - x[:, 0, :, 1]) - (x[:, 1, :, 0] - x[:, 1, :, 1])
        np.testing.assert_array_equal(val, raw[name_])
    x = raw["oldLogits"]
    np.testing.assert_array_equal(x[:, :, 0] - x[:, :, 1], raw["oldMargin"])
    np.testing.assert_array_equal(raw["delta"][:, 0], -raw["delta"][:, 1])
    days = _get(raw, "values", (3, 256, 8, 8))
    written = days[np.arange(3)[:, None], p, selected]
    sample = np.concatenate([raw["logits"][:, :, p], written[:, None]], axis=1)
    errors["liveError"], errors["liveChanges"] = _compare(
        sample, _get(raw, "live", (3, 3, 120, 8))
    )
    altered = []
    for key in ("wrong", "restored"):
        idx = ep[key].T[use]
        altered.append(days[np.arange(3)[:, None, None], np.arange(256)[:, None], idx])
    errors["receiptError"], errors["receiptChanges"] = _compare(
        np.stack(altered, 1), _get(raw, "receipt", (3, 2, 256, 32, 8))
    )
    errors["validMechanism"] = np.asarray(
        all(
            (np.asarray(x) < (0.003 if k.endswith("Error") else 1)).all()
            for k, x in errors.items()
        )
    )
    return errors


def report():
    public, ep, locked, score = [data.read(n) for n in (8623, 8624, 8627, 8628)]
    pairs = _recover(ep, "test")
    past = data.previous.read(8615)
    for name in data.MODELS:
        for k in ("learned", "orientation", "single_mean_h", "finalMean"):
            np.testing.assert_array_equal(ep[name + "_" + k], past[name + "_" + k])
        for i in range(3):
            for k in ("linearF_v", "internal_v", "single"):
                old = f"single_s{i}_internal_v" if k == "single" else f"s{i}_{k}"
                np.testing.assert_array_equal(
                    ep[name + "_" + k][i], past[name + "_" + old]
                )
    index = {t: i for i, t in enumerate(bank())}
    canonical = np.array([index[t] for t in public["prompts"]])
    verified = recount(locked["prediction"], pairs, canonical)
    for key, x in verified.items():
        np.testing.assert_allclose(x, score[key], atol=1e-11, rtol=0, err_msg=key)
    rows = []
    for j, name in enumerate(data.MODELS):
        raw = data.read(8625 + j)
        result = mechanism(raw, ep, name)
        rebuilt = rebuild(name, raw["h"], raw["final"])
        np.testing.assert_array_equal(rebuilt["rows"], ep[name + "_rows"])
        np.testing.assert_allclose(
            rebuilt["centers"], ep[name + "_center"], atol=1e-10, rtol=0
        )
        result["rebuildError"] = np.max(abs(rebuilt["score"] - locked["score"][j]))
        np.testing.assert_allclose(
            rebuilt["score"], locked["score"][j], atol=1e-9, rtol=0
        )
        audit = check(raw, pairs, rebuilt["score"])
        for k, x in audit.items():
            np.testing.assert_array_equal(x, locked[k][j])
        pred = audit["prediction"]
        np.testing.assert_array_equal(audit["mismatch"], score["mismatch"][j])
        target = verified["target"]
        for i, col in enumerate((1, 2, 3, 4, 15, 16, 21)):
            win = pred[:, 0] == target
            baseline = pred[:, col] == target
            for key, valid in (
                ("changedVs", pred[:, 0] != pred[:, col]),
                ("fixed", win & ~baseline),
                ("broken", baseline & ~win),
            ):
                np.testing.assert_array_equal(valid.sum((1, 2)), score[key][j, :, i])
        for key, x in costs(raw, target, ~audit["mismatch"].any(0)).items():
            np.testing.assert_allclose(
                x, score["cost_" + key][j], atol=1e-10, rtol=1e-11, err_msg=key
            )
        for primary, direct, key in ((0, 3, "sourceChanges"), (2, 4, "hardChanges")):
            src = raw["margin" if primary == 0 else "hardMargin"] >= 0
            keep = pred[:, direct, :, 0] == pairs[0, 0]
            np.testing.assert_array_equal((keep != src).sum(1), score[key][j])
        np.testing.assert_array_equal(
            (raw["receipt"][:, 1].argmax(-1) != pred[:, 0]).sum((1, 2)),
            score["restoreError"][j],
        )
        rows.append(result)
    out = stack(rows)
    ok = (
        out["validMechanism"]
        & (score["disabledMax"] == 0).all(1)
        & (score["restoreError"] == 0).all(1)
    )
    out["consistent"] = ok
    out["timingValid"] = score["cost_valid"] & ok[:, None]
    h = score["cost_hits"]
    w = score["cost_wallSum"]
    e = score["cost_joules"]
    saving = (
        (20 * w[:, 0] <= 19 * w[:, 3])
        & (20 * e[:, 0] * h[:, 3] <= 19 * e[:, 3] * h[:, 0])
        & score["cost_valid"][:, 0]
        & score["cost_valid"][:, 3]
    )
    np.testing.assert_array_equal(saving, score["saves"])
    out["candidate"] = ok & verified["eligible"]
    out["replacement"] = ok & verified["close"] & saving
    return {
        "run": 8629,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8615, *range(8623, 8629))],
        "models": data.MODELS,
        "layout": "Replay historical ridge by eigendecomposition. Reconcile every policy column and the chronological costs. Check positive, negative and day interventions against recorded model calls and recomputed corrections.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8629, "verify"), *report())
