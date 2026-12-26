"""Frozen toy experiment on prediction accuracy beyond immediate confidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_tangent_fit as fit
import rtm_repair_memodaydory_tangent_grade as grade
import rtm_repair_memodaydory_tangent_trial as trial
import torch

REG = "920440ca649dde808e90ade069706db3b4d1fcc4"
META = {
    "registration": REG,
    "seeds": list(fit.BASES),
    "reliability": list(fit.RATES),
    "pairs": fit.SIZE,
    "checks": fit.CHECKS,
    "required": trial.REQUIRED,
    "arms": list(trial.ARMS),
    "direct": list(trial.DIRECT),
    "steps": fit.STEPS,
    "lr": fit.LR,
    "threshold": 0.25,
    "scope": "synthetic single-token suffix, no Dory 4B",
    "primary": "turn",
    "numpy": np.__version__,
    "torch": str(torch.__version__),
}


def collect(path):
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    io.save(path, META, trial.capture())


def check_archive(raw, replica):
    if raw.keys() != replica.keys():
        raise ValueError("Lost a trace")
    for field, a in raw.items():
        b = replica[field]
        if (
            a.dtype != b.dtype
            or a.shape != b.shape
            or a.tobytes() != b.tobytes()
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"Changed field {field}")


def unit(h):
    return h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)


def decision(signals):
    timing = np.where(
        abs(signals[..., 0]) >= 0.25, 0, np.where(abs(signals[..., 1]) >= 0.25, 1, 2)
    )
    return timing, np.take_along_axis(signals, timing[..., None], axis=-1)[..., 0] > 0


def audit(record, params):
    h = record["h"]
    theta = params["heads"][0].numpy()
    relation = params["relation"].numpy()
    r = unit(h).mean(axis=1) @ relation[:-1] + relation[-1]
    np.testing.assert_allclose(record["g"], r, rtol=1e-10, atol=1e-10)
    o = unit(h) @ theta[:-1] + theta[-1]
    a = np.zeros_like(o)
    for i, (s, t) in enumerate(o):
        if abs(r[i]) >= 0.25 and max(abs(s), abs(t)) < 0.25:
            polarity = np.sign(s + t * np.sign(r[i]))
            a[i, 0] = polarity * min(1, abs(r[i]))
            a[i, 1] = np.sign(r[i]) * a[i, 0]
    np.testing.assert_allclose(a, record["a"], rtol=1e-10, atol=1e-10)
    if not np.array_equal(np.sign(a), np.sign(record["a"])):
        raise ArithmeticError("Wrong confidence gate")
    x = torch.from_numpy(h.copy())
    backup = x.clone()
    serial = trial.forecast(x, params, serial=True)
    errors = {}
    for k in ("signals", "moved", "reverse"):
        ref = serial[k].numpy()
        tol = 1e-9 if k == "signals" else 1e-10
        np.testing.assert_allclose(record[k], ref, atol=tol, rtol=tol)
        errors[k] = float(abs(record[k] - ref).max())
    for left, right in zip(
        decision(record["signals"]), decision(serial["signals"].numpy()), strict=True
    ):
        if not np.array_equal(left, right):
            raise ArithmeticError("Serial decisions disagree")
    radius = np.linalg.norm(h, axis=-1)
    for k in ("moved", "reverse"):
        changed = record[k]
        norm = np.linalg.norm(changed, axis=-1)
        probe = unit(changed) @ theta[:-1] + theta[-1]
        np.testing.assert_allclose(probe, o, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(norm, radius, rtol=1e-10, atol=1e-10)
        ratio = np.linalg.norm(changed - h, axis=-1) / radius
        if np.any(ratio > 0.05 + 1e-10):
            raise ArithmeticError("Exceeded rotation budget")
        errors[k + "Norm"] = float(abs(norm - radius).max())
        errors[k + "Readout"] = float(abs(probe - o).max())
        errors[k + "MaxRatio"] = float(ratio.max())
    # Undo via the retained snapshot to avoid inverse rounding and tangent drift.
    x.copy_(torch.from_numpy(record["moved"]))
    x.copy_(backup)
    scale = torch.from_numpy(record["a"])
    again = fit.turn(x, params["heads"], params["vector"], scale)
    if (
        x.numpy().tobytes() != h.tobytes()
        or again.numpy().tobytes() != record["moved"].tobytes()
    ):
        raise ArithmeticError(
            "Retracting and reapplying a turn did not restore the original bits"
        )
    return errors


def panel(record, params, y):
    errors = audit(record, params)
    signals = record["signals"]
    allowed = np.broadcast_to(record["a"] != 0, signals.shape[:-1])
    probe = record["probe"]
    checked = trial.recheck(signals, probe)
    reports = {}
    for name, values in (("raw", signals), ("checked", checked)):
        masks = (
            allowed
            if name == "raw" or probe.sum() >= trial.REQUIRED
            else np.zeros_like(allowed)
        )
        rows = grade.summarize(values, masks, y)
        if not grade.verify(values, masks, y, rows):
            raise ArithmeticError("Incorrect grade")
        reports[name] = dict(zip(trial.ARMS, rows, strict=True))
    count = int(probe.sum())
    correct = (record["g"] > 0) == (y[:, 0] == y[:, 1])
    return {
        "checkHits": count,
        "use": count >= trial.REQUIRED,
        "relationHits": int(correct.sum()),
        "relationEligibleHits": int(correct[allowed[0, :, 0]].sum()),
        "audit": errors,
        **reports,
    }


def verdict(panels):
    checks = []
    for block in panels:
        stable = block[0]["raw"]
        me = stable["turn"]
        checks.append(
            {
                "accuracy": all(
                    me["hits"] > stable[name]["hits"]
                    for name in trial.ARMS
                    if name != "turn"
                ),
                "work": all(me["work"] < stable[name]["work"] for name in trial.DIRECT),
                "rechecked": all(
                    x["checked"]["turn"]["hits"] >= x["raw"]["plain"]["hits"]
                    for x in block[1:]
                ),
            }
        )
    return {
        "criteria": checks,
        "eligible": all(all(check.values()) for check in checks),
    }


def score(path, seal):
    data = io.load(path, seal)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Protocol drift")
    check_archive(data, trial.capture())
    panels = []
    for j, seed in enumerate(fit.BASES):
        params = {
            k: torch.from_numpy(data[k][j])
            for k in ("heads", "relation", "vector", "coef")
        }
        groups = []
        for i, rate in enumerate(fit.RATES):
            rec = {
                k: data[k][j, i]
                for k in ("h", "moved", "reverse", "signals", "probe", "g", "a")
            }
            _, y = fit.sample(seed + 3 + i, fit.SIZE, rate)
            groups.append(panel(rec, params, y.numpy() > 0))
        panels.append(groups)
    return {
        "protocol": META,
        "seal": seal,
        "reproduced": True,
        "eligibleTrainingPairs": data["train"].sum(axis=1).tolist(),
        "lossFirstLast": data["loss"][:, :, [0, -1]].tolist(),
        "panels": panels,
        **verdict(panels),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "collect" and not args.seal:
        collect(args.path)
    elif args.stage == "score" and args.seal:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
    else:
        parser.error("Require seal for scoring only")
