"""R1684. Direct conditional training versus post-hoc conditional projection."""

import json
import sys

import numpy as np
import rtm_trust_cause_conditional_fit as fit
import rtm_trust_cause_conditional_reference as baseline
import rtm_trust_cause_transfer as transfer
import torch

study = transfer.study
prior, seal = study.prior, study.seal
REF = "c43ac2c15a73e972d65f03d763bb86348516fe11be32b2e6e7dbc926eb48c871"


def conditional_metrics(z, ph, counts):
    active = np.isin(ph, [1, 2])
    gold = ph == 1
    loss = {}
    masks = {"active": active, "changedRule": gold, "inspectionFault": ph == 2}
    for k, v in z.items():
        c, f = v[..., 1], v[..., 2]
        assert (c[active] + f[active] > 0).all()
        loss[k] = (transfer.factors.ratio(c, c + f) - gold) ** 2
    return {
        "brier": {
            k: {key: float(a[mask].mean()) for key, mask in masks.items()}
            for k, a in loss.items()
        },
        "vs": {
            k: {
                key: study.score.compare(a - loss["internal"], mask, counts)
                for key, mask in masks.items()
            }
            for k, a in loss.items()
            if k != "internal"
        },
    }


def reference(lock):
    key, p = prior.read(fit, lock)
    controls = {}
    for model, digest, prefix in (
        (prior.fit, study.previous.bound.LOCK, "prior_"),
        (study.previous.fit, study.OLD, "old_"),
        (study.fit, transfer.archive.LOCK, "states_"),
    ):
        source, x = prior.read(model, digest)
        assert source == key
        controls.update(dict(zip([prefix + k for k in model.ARMS], x, strict=True)))
    path = prior.root / "rtm-autoresearch-1676-states.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["archive"] == key and ref["source"] == transfer.archive.LOCK
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(study.fit.PATH, allow_pickle=False) as g,
    ):
        for k in ("visible", "phase", "state", "teacher"):
            np.testing.assert_array_equal(f[k], g[k])
        old = g["joint"]
        z = f["joint"]
        base = old[-1]
        for v in z:
            np.testing.assert_allclose(
                transfer.cause_only(base, v), v, rtol=0, atol=1e-10
            )
        np.testing.assert_allclose(z[5], base, atol=1e-10, rtol=0)
        post = {
            k: transfer.cause_only(base, old[fit.ARMS.index(k)]) for k in transfer.KINDS
        }
    assert (
        seal.sha(baseline.PATH)
        == "9e2bf85902efb3c528d40fabfcc239898838814ed0bdd691934b73c2fda523b0"
    )
    with np.load(baseline.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["names"]) == transfer.KINDS
            and str(f["weights"]) == transfer.archive.LOCK
        )
        np.testing.assert_array_equal(np.stack(list(post.values())), f["joint"])
    controls.update(
        {"post_" + k: v[..., 1].sum(-1).reshape(8, 32, 64) for k, v in post.items()}
    )
    assert len(controls) == 30
    for name, source, sl, args in prior.reference():
        original = args[3]
        assert key == source
        all_prior = original | {k: v[sl] for k, v in controls.items()}
        assert len(all_prior) == 110
        new = dict(zip(fit.ARMS, p[:, sl], strict=True))
        yield name, key, sl, args, all_prior, new, z, post, ref


def report(lock):
    panels = {}
    for name, key, sl, args, all_prior, new, z, post, ref in reference(lock):
        items, y, phase, _, counts = args
        out = prior.evaluate(items, y, phase, all_prior, counts, new, expected=118)
        assert len(ref["panels"][name]["brier"]) == 104
        for k, v in ref["panels"][name]["brier"].items():
            assert (
                abs(out["brier"][("states_" if k in fit.ARMS else "") + k] - v) < 1e-12
            )
        valid = np.array([e["matched"] for e in items], bool)
        ph = phase[valid].reshape(4, 2, 8, 64)
        delta = (all_prior["post_internal"] - y) ** 2 - (new["internal"] - y) ** 2
        out["vsPost"] = study.by_phase(delta[valid].reshape(ph.shape), ph, counts)
        d = dict(zip(fit.ARMS, z, strict=True)) | {
            "post_" + k: v for k, v in post.items()
        }
        state = {
            k: v.sum(-1).reshape(8, 32, 64, 4)[sl][valid].reshape(*ph.shape, 4)
            for k, v in d.items()
        }
        out["conditional"] = conditional_metrics(state, ph, counts)
        panels[name] = out
    return {
        "run": 1684,
        "source": lock,
        "archive": key,
        "primary": "internal",
        "newTargets": 0,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    prior.fit.net.b.decoder.print_report(report(sys.argv[1]))
