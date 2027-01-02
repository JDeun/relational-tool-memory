"""R1678. Transfer to two archived inspection schedules on the same 64 pairs."""

import json
import sys

import numpy as np
import rtm_trust_cause_schedules as trial
import rtm_trust_sign_rule as sign
import torch

adapt, seal = trial.adapt, trial.seal
REF = "2049030f55b8b2df73b6c1cd91948510bb9a9137895547571081678241887f07"
SIGN = "e90c2cfa851c9c6b593a453227389ccb25254e081f11479ddbb4669d74a158d2"


def metrics(z, y, phase, cut):
    active = np.isin(phase, [1, 2])
    seen = np.arange(64) >= np.repeat(cut, 2)[:, None]
    hidden = active & ~seen
    np.testing.assert_array_equal(hidden[::2], hidden[1::2])
    assert (phase[::2][hidden[::2]] != phase[1::2][hidden[::2]]).all()
    p = z[..., 1].sum(-1)
    c, f = z[:, :, 1:3].sum(-1).transpose(2, 0, 1)
    assert (c[active] + f[active] > 0).all()
    r = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
    np.testing.assert_allclose(
        r[::2][hidden[::2]], r[1::2][hidden[::2]], atol=1e-8, rtol=0
    )
    cause = (r - (phase == 1)) ** 2
    assert abs(cause[hidden].mean() - 0.25 - ((r[hidden] - 0.5) ** 2).mean()) < 1e-8
    tool = (p - y) ** 2
    state = ((z.sum(-1) - np.eye(4)[phase.clip(max=3)]) ** 2).sum(-1)
    result = {
        "tool": float(tool.mean()),
        "cause": float(cause[active].mean()),
        "state": float(state.mean()),
    }
    masks = {"hidden": hidden, "visible": active & seen}
    masks.update({k: phase == i for i, k in enumerate(seal.score.NAMES)})
    for key, mask in masks.items():
        assert mask.any()
        v = {
            "n": int(mask.sum()),
            "tool": float(tool[mask].mean()),
            "state": float(state[mask].mean()),
        }
        if active[mask].all():
            v["cause"] = float(cause[mask].mean())
        result[key] = v
    for label, i in (("faultSeen", 2), ("changeSeen", 1)):
        mask = seen & (phase == i)
        assert mask.any()
        result[label] = {
            "n": int(mask.sum()),
            "tool": float(tool[mask].mean()),
            "cause": float(cause[mask].mean()),
        }
    return tool, result


def gate(vs, ours, off):
    return bool(
        all(v["pass"] and min(v["families"]) > 0 for v in vs.values())
        and ours["cause"] <= off["cause"]
        and all(ours[k]["tool"] <= off[k]["tool"] for k in seal.score.NAMES[1:])
    )


def assess(values, y, phase, cut, mode, ref):
    stats, losses = {}, {}
    for k, v in values.items():
        losses[k], stats[k] = metrics(v, y, phase, cut)
    original = stats["off"]
    assert ref["checks"] == 8 and original["hidden"]["n"] == ref["hidden"]
    for label in ("tool", "cause"):
        assert abs(original[label] - ref[label]) < 1e-12
    if mode == "active":
        assert seal.sha(sign.PATH) == SIGN
        saved = json.loads((seal.root / "rtm-autoresearch-1651-sign.json").read_bytes())
        assert saved["source"] == SIGN
        with np.load(sign.PATH, allow_pickle=False) as f:
            assert len(f["names"]) == 45
            for k, z in zip(f["names"], f["predictions"], strict=True):
                v = (z[..., 1].sum(-1) - y) ** 2
                assert abs(v.mean() - saved["metrics"][k]["tool"]) < 1e-12
                if k == "off":
                    np.testing.assert_allclose(v, losses["off"], atol=1e-10, rtol=0)
                losses["sign_" + k] = v
    vs = {
        k: adapt.study.compare(v - losses["internal"], True)
        for k, v in losses.items()
        if k != "internal"
    }
    assert len(vs) == (57 if mode == "active" else 12)
    return {
        "stats": stats,
        "vs": vs,
        "best": min(vs, key=lambda k: vs[k]["gain"]),
        "pass": gate(vs, stats["internal"], original),
    }


def report(lock):
    assert seal.sha(trial.PATH) == lock
    path = seal.root / "rtm-autoresearch-1207-policy.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["forecasts"] == adapt.LOCK
    x, cuts = trial.inputs()
    off = 2 * x[:, 8:].numpy().reshape(2, 128, 64, 4, 2)
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == adapt.LOCK and tuple(f["schedules"]) == trial.MODES
        assert tuple(f["weights"]) == (trial.study.OLD, trial.LOCK)
        np.testing.assert_array_equal(f["cuts"], cuts)
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        assert all(
            max(v.values()) < 1e-8 for v in json.loads(str(f["checks"])).values()
        )
        values = dict(zip(f["names"].tolist(), f["joint"], strict=True))
        assert len(values) == 13
        np.testing.assert_allclose(values["off"], off, atol=1e-10, rtol=0)
        for v in values.values():
            trial.verify(v, off, cuts)
    _, y, phase = adapt.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    assert np.isin(phase, [1, 2]).sum() == 1774
    panels = {
        mode: assess(
            {k: v[i] for k, v in values.items()},
            y,
            phase,
            cuts[i],
            mode,
            ref["arms"][mode],
        )
        for i, mode in enumerate(trial.MODES)
    }
    return {
        "run": 1678,
        "source": lock,
        "heldTargets": 8192,
        "newTargets": 0,
        "pairs": 64,
        "primary": "active",
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    adapt.b.decoder.print_report(report(sys.argv[1]))
