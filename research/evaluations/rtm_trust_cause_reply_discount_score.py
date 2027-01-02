"""R1703. Score learned discounts and verify every preceding alternative."""

import json
import sys

import numpy as np
import rtm_trust_cause_reply_discount as fit
import rtm_trust_cause_reply_evidence_score as previous
import torch

seal, study = previous.seal, previous.study
REF = "ac8a9989fd1e40d7ffd26a1a0ba837edd1d5b0f88f40a9ab94df10176db1c155"
LOCK = "181c053348ce411854abd39c057ecb4c56a7a08fe0271ef4a71811f99b44a290"


def panels():
    path = seal.root / "rtm-autoresearch-1700-evidence.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    archive, values, _ = previous.read(LOCK)
    assert ref["source"] == LOCK and ref["archive"] == archive
    for name, key, sl, args, valid, p in previous.panels():
        assert archive == key
        old = {
            ("always_" + k if k in ("internal", "no_relation") else k): v
            for k, v in p.items()
        }
        old.update({k: v[sl] for k, v in values.items()})
        old["internal"] = old.pop("internal_against")
        old["no_relation"] = p["no_relation"]
        expected = ref["panels"][name]["brier"]
        assert len(old) == 174 and set(old) == set(expected)
        for k, v in old.items():
            assert abs(((v - args[1]) ** 2)[valid].mean() - expected[k]) < 1e-12
        yield name, key, sl, args, valid, old


def rates(w, live, ph):
    masks = {"all": np.ones_like(ph, bool)} | {
        k: ph == i for i, k in enumerate(seal.score.NAMES)
    }
    result = {}
    for k, m in masks.items():
        v = w[m & live]
        result[k] = {
            "n": len(v),
            "mean": float(v.mean()) if len(v) else None,
            "fullTrust": float((v <= 1e-12).mean()) if len(v) else None,
            "ignore": float((v >= 1 - 1e-12).mean()) if len(v) else None,
        }
    return result


def report(lock):
    key, pred = study.prior.read(fit, lock)
    assert seal.sha(fit.old.last.PATH) == fit.old.data.HELD
    assert seal.sha(fit.old.PATH) == previous.fractions.LOCK
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(fit.old.last.PATH, allow_pickle=False) as g,
        np.load(fit.old.PATH, allow_pickle=False) as h,
    ):
        for k in (
            "visible",
            "teacher",
            "phase",
            "state",
            "heldReplies",
            "trainingReplies",
        ):
            np.testing.assert_array_equal(f[k], h[k])
        assert (f["firstGrad"] > 0).all()
        live = np.abs(g["delta"].reshape(8, 32, 64)) > fit.old.last.EPS
        z = f["joint"]
        np.testing.assert_array_equal(z[-1], h["joint"][-1])
        w = fit.fractions(z)
        np.testing.assert_array_equal(w, f["discount"])
        w = w.reshape(8, 8, 32, 64)
        for v in z:
            np.testing.assert_allclose(
                study.transfer.cause_only(z[-1], v), v, atol=1e-10, rtol=0
            )
    results = {}
    for name, archive, sl, args, valid, p in panels():
        assert key == archive
        items, y, phase, _, counts = args
        controls = {("priorGate_" + k if k in fit.ARMS else k): v for k, v in p.items()}
        new = dict(zip(fit.ARMS, pred[:, sl], strict=True))
        out = study.prior.evaluate(items, y, phase, controls, counts, new, expected=182)
        ph = phase[valid].reshape(4, 2, 8, 64)
        for arm in ("always_internal", "half"):
            diff = (p[arm] - y) ** 2 - (new["internal"] - y) ** 2
            out["vs_" + arm] = study.study.by_phase(
                diff[valid].reshape(ph.shape), ph, counts
            )
        out["discount"] = {}
        for i, k in enumerate(fit.ARMS):
            ww = w[i, sl]
            np.testing.assert_allclose(
                new[k],
                p["age_both"] + ww * (p["undo"] - p["age_both"]),
                rtol=0,
                atol=1e-10,
            )
            out["discount"][k] = rates(ww[valid], live[sl][valid], phase[valid])
        results[name] = out
    return {
        "run": 1703,
        "archive": key,
        "source": lock,
        "newTargets": 0,
        "primary": "internal",
        "panels": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
