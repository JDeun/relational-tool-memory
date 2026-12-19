"""R1766–67. Decompose fault-mass shifts and grade the protected forecast."""

import json
import sys

import numpy as np
import rtm_trust_cause_fault_floor as trial
import torch

fit, reader = trial.fit, trial.reader
audit = trial.limit.audit


def split(off, free, floor, cap, pin):
    # Positive means lower Brier. Average over both orders of relaxing the pin.
    other = off - pin
    down = ((pin - cap) + (floor - free)) / 2
    up = ((pin - floor) + (cap - free)) / 2
    np.testing.assert_allclose(other + down + up, off - free, atol=1e-12, rtol=0)
    return {
        "other": other,
        "down": down,
        "up": up,
        "free": off - free,
        "floor": off - floor,
        "floorVsFree": free - floor,
    }


def components(losses, valid, phase):
    counts = audit.study.trial.grade.prev.previous.old.earlier.score.draws()
    out = {}
    for mode, start in (("usual", 0), ("shifted", 128)):
        idx = np.flatnonzero(valid[start : start + 128]) + start
        parts = split(
            losses["no_episode"],
            losses["free_internal"],
            losses["internal"],
            losses["cap_internal"],
            losses["pin_internal"],
        )

        def take(a, idx=idx):
            return a[idx].reshape(4, 2, 8, 64)

        masks = {s: phase == i for i, s in enumerate(audit.score.NAMES)}
        masks["all"] = np.ones_like(phase, bool)
        out[mode] = {
            s: {
                k: audit.score.compare(take(v), take(m), counts)
                for k, v in parts.items()
            }
            for s, m in masks.items()
        }
    return out


def read(lock):
    assert reader.sha(trial.PATH) == lock
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == trial.limit.LOCK
        assert tuple(f["names"]) == fit.ARMS and tuple(f["modes"]) == trial.MODES
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        joint = f["joint"]
        assert float(f["error"]) < 1e-10 and joint.shape == (8, 2, 256, 64, 4, 2)
        assert joint.min() >= 0
    original, b, _ = audit.load(trial.limit.LOCK)
    np.testing.assert_allclose(original, joint[..., 1].sum(-1), rtol=0, atol=1e-10)
    return joint, b


def forecasts(joint, base):
    for mode in trial.MODES:
        for k, z in zip(fit.ARMS, joint, strict=True):
            v = trial.project(base, z, mode)
            name = k if mode == "floor" else mode + "_" + k
            yield name, v[..., 1].sum(-1)


def report(lock):
    raw = reader.root / "rtm-autoresearch-1762-sensitivity.json"
    assert reader.sha(raw) == trial.limit.REF
    prior = json.loads(raw.read_bytes())
    joint, b = read(lock)
    _, index, y, valid, groups, states = audit.timing.inputs()
    doc, data = reader.inputs()
    phase = []
    for item in doc["entries"]:
        arc = reader.panel.b.fresh.read(fit.grade.audit.seal.target(item["version"]))
        phase.append(fit.grade.audit.trial.decode(item, arc, groups[0][1]["seal"])[1])
    phase = np.stack(phase).reshape(y.shape)
    novel = np.array([e["data"]["novel"] for e in doc["entries"]], bool).reshape(
        256, -1
    )[:, 0]
    np.testing.assert_array_equal(groups[1][2]["direct"], b)
    m = fit.moments(fit.coefficients(index, data[2], b))
    costs = {}
    for name, p in forecasts(joint, data[4][:2]):
        value = fit.expected(
            torch.from_numpy(p.reshape(2, -1)), torch.from_numpy(y.ravel()), m
        )
        costs[name] = value.numpy().reshape(y.shape)
    assert len(costs) == 32
    for k in ("no_episode", "no_relation"):
        for mode in ("free", "cap", "pin"):
            np.testing.assert_allclose(
                costs[mode + "_" + k], costs[k], atol=1e-10, rtol=0
            )
    result = audit.grade(
        costs, valid, phase, novel, groups[1][1]["panels"], states["3"]
    )
    for name, panel in result.items():
        for k, v in prior["panels"][name]["brier"].items():
            assert abs(panel["brier"]["free_" + k] - v) < 1e-12
    return {
        "runs": [1766, 1767],
        "exploratory": True,
        "newTargets": 0,
        "source": lock,
        "primary": "floor",
        "attribution": components(costs, valid, phase),
        "panels": result,
        "pass": all(p["pass"] for p in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
