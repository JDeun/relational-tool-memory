"""R1691. Test neutral cause evidence against R1684 and scalar controls."""

import json
import sys

import numpy as np
import rtm_trust_cause_last as old
import rtm_trust_cause_neutral_fit as fit
import torch

seal, study = old.seal, old.study
REF = "1268f656a217653580d5eacebe27bd3488c22f45b5faeae8a08d24b36461f032"


def directions(off, values):
    data = seal.fixed.direct.data
    h, _ = data.source.learn()
    x = data.encode(off.reshape(-1, 64, 4, 2), data.freq.cumulative(h[3, 0])).reshape(
        -1, 16
    )
    _, c, _ = old.factor(off)
    d = 2 * (x[:, :2] - x[:, 8:10]).sum(-1)
    rows = {}
    for name, v in values.items():
        move = old.direction(old.factor(v)[1] - c)
        rates = {}
        for k, s in (("timing", d), ("cause", c - 0.5)):
            sign = old.direction(s)
            rates[k] = {
                "same": int((move == sign).sum()),
                "reverse": int((move == -sign).sum()),
                "ties": int((sign == 0).sum()),
            }
        rows[name] = rates | {"rows": len(c), "ties": int((move == 0).sum())}
    return rows


def report(lock):
    key, _ = study.prior.read(fit, lock)
    path = seal.root / "rtm-autoresearch-1684-conditional.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["source"] == old.LOCK and ref["archive"] == key
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(old.net.PATH, allow_pickle=False) as g,
    ):
        for k in ("visible", "phase", "teacher", "state"):
            np.testing.assert_array_equal(f[k], g[k])
        z = f["joint"]
        np.testing.assert_array_equal(z[-1], g["joint"][-1])
        np.testing.assert_allclose(z[5], z[-1], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(fit.odds(z[-1]), f["odds"])
        values = dict(zip(fit.ARMS, z, strict=True)) | dict(
            zip(f["versions"].tolist(), f["odds"], strict=True)
        )
    assert len(values) == 11
    scalar = directions(z[-1], values)
    panels = {}
    for name, source, sl, args, prior, pred, prev, _, _ in study.reference(old.LOCK):
        assert key == source
        items, y, phase, _, counts = args
        valid = np.array([e["matched"] for e in items], bool)
        ph = phase[valid].reshape(4, 2, 8, 64)
        controls = prior | {"timeInput_" + k: v for k, v in pred.items()}
        new = {k: v[..., 1].sum(-1).reshape(8, 32, 64)[sl] for k, v in values.items()}
        out = study.prior.evaluate(items, y, phase, controls, counts, new, expected=129)
        original = ref["panels"][name]["brier"]
        assert len(original) == 118
        for k, v in original.items():
            assert (
                abs(out["brier"][("timeInput_" if k in fit.ARMS else "") + k] - v)
                < 1e-12
            )
        diff = (pred["internal"] - y) ** 2 - (new["internal"] - y) ** 2
        out["vsTiming"] = study.study.by_phase(
            diff[valid].reshape(ph.shape), ph, counts
        )
        state = {
            k: v.sum(-1).reshape(8, 32, 64, 4)[sl][valid].reshape(*ph.shape, 4)
            for k, v in (values | {"timeInput_internal": prev[0]}).items()
        }
        out["conditional"] = study.conditional_metrics(state, ph, counts)
        panels[name] = out
    return {
        "run": 1691,
        "source": lock,
        "archive": key,
        "directions": scalar,
        "newTargets": 0,
        "primary": "internal",
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
