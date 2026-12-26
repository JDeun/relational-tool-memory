"""R1686. Does agreement with the latest verification reduce tool and cause loss?"""

import json
import sys

import numpy as np
import rtm_trust_cause_last as trial
import torch

seal, study = trial.seal, trial.study
REF = "1268f656a217653580d5eacebe27bd3488c22f45b5faeae8a08d24b36461f032"


def case_stats(v, off, y, ph, mask):
    active = np.isin(ph, [1, 2])
    r = trial.factor(v)[1]
    c = trial.factor(off)[1]
    p = off[..., 1].sum(-1)
    q = v[..., 1].sum(-1)
    gold = ph == 1
    gate = np.where(mask, r, c)
    tool = np.where(mask, q, p)
    rows = {}
    for name, idx in {
        "all": np.ones_like(active),
        "active": active,
        **{k: ph == i for i, k in enumerate(seal.score.NAMES)},
    }.items():
        live = idx & active
        rows[name] = {
            "n": int(idx.sum()),
            "used": int((mask & idx).sum()),
            "tool": float(((tool - y) ** 2)[idx].mean()),
            "cause": float(((gate - gold) ** 2)[live].mean()) if live.any() else None,
        }
    return rows


def report(lock):
    assert seal.sha(trial.PATH) == lock
    path = seal.root / "rtm-autoresearch-1684-conditional.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            str(f["weights"]) == ref["source"] == trial.LOCK
            and str(f["post"]) == trial.POST
        )
        assert str(f["source"]) == ref["archive"]
        names = f["names"].tolist()
        masks = f["masks"].reshape(36, 8, 32, 64)
        tool = f["tool"].reshape(38, 8, 32, 64)
        delta = f["delta"].reshape(8, 32, 64)
        assert not delta[f["latest"].reshape(8, 32, 64) < 0].any()
    panels = {}
    for name, key, sl, args, baseline, pred, z, post, _ in study.reference(trial.LOCK):
        assert ref["archive"] == key
        items, y, ph, _, counts = args
        valid = np.array([e["matched"] for e in items], bool)
        controls = baseline | {
            ("always" if k == "internal" else k): v
            for k, v in pred.items()
            if k != "no_relation"
        }
        forecasts = dict(zip(names, tool[:, sl], strict=True))
        forecasts["internal"] = forecasts.pop("internal_agree")
        forecasts["no_relation"] = pred["no_relation"]
        out = study.prior.evaluate(
            items, y, ph, controls, counts, forecasts, expected=156
        )
        original = ref["panels"][name]["brier"]
        assert len(original) == 118
        for k, v in original.items():
            assert abs(out["brier"]["always" if k == "internal" else k] - v) < 1e-12
        off = z[-1].reshape(8, 32, 64, 4, 2)[sl]
        values = dict(zip(trial.net.ARMS, z, strict=True)) | {
            "post_" + k: v for k, v in post.items()
        }
        details = {}
        for i, label in enumerate(names[:36]):
            arm, mode = label.rsplit("_", 1)
            v = values[arm].reshape(8, 32, 64, 4, 2)[sl]
            move = trial.factor(v)[1] - trial.factor(off)[1]
            mask = trial.gate(delta[sl], move)[mode]
            np.testing.assert_array_equal(mask, masks[i, sl])
            np.testing.assert_allclose(
                tool[i, sl],
                np.where(mask, v[..., 1].sum(-1), pred["no_relation"]),
                rtol=0,
                atol=1e-10,
            )
            details[label] = case_stats(
                v[valid], off[valid], y[valid], ph[valid], mask[valid]
            )
            assert (
                abs(
                    details[label]["all"]["tool"]
                    - out["brier"]["internal" if label == "internal_agree" else label]
                )
                < 1e-12
            )
        diff = (pred["internal"] - y) ** 2 - (forecasts["internal"] - y) ** 2
        out["vsAlways"] = study.study.by_phase(
            diff[valid].reshape(4, 2, 8, 64), ph[valid].reshape(4, 2, 8, 64), counts
        )
        out["cases"] = details
        panels[name] = out
    return {
        "run": 1686,
        "source": lock,
        "primary": "internal_agree",
        "archive": ref["archive"],
        "newTargets": 0,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
