"""R1850. Audit calibrated likelihoods against all fixed previous readouts."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_direction_score as prev
import rtm_trust_analog_likelihood as fit
import torch

phase, prior, base = prev.phase, prev.prior, prev.base
PRIMARY = "likelihood_internal_after"
REF = "30b3bf6086ddefae3fca23647eca908174ece944ca13deafb4def771aa05ba24"
LOCK = "100b9e4b6cb3298d564da4fd09d8dc9ae1e694ffec535a4bcf7f041ab95e584a"


def predicted(ctx, s, e):
    # Independently multiply the first-to-second reply odds by w**(2*sign).
    j, sign = ctx.numpy()
    w = np.exp(np.log(2.0) * np.tanh(s))
    a = j[0] * w[..., None] ** (2 * sign[0])
    b = j[1]
    frac = np.divide(a, a + b, out=np.zeros_like(a), where=a + b > 0)
    joint = np.stack([frac, 1 - frac], axis=-4) * j.sum(0)
    np.testing.assert_allclose(
        joint.sum(-4), np.broadcast_to(j.sum(0), a.shape), atol=1e-12, rtol=0
    )
    delivery = (1 - e) * joint + e * np.flip(joint, axis=-4)
    v = delivery / delivery.sum((-2, -1), keepdims=True)
    observed = fit.posterior(fit.calibrated(ctx, torch.from_numpy(s)), e).numpy()
    np.testing.assert_allclose(v, observed, atol=1e-12, rtol=0)
    return v


def reconstruction(pair, s):
    z, q = pair
    ctx = fit.context(pair)
    error = 0.0
    for i in range(2):
        _, side, j = fit.from_reply(z[i], z[2], q[i])
        sig = np.array([1.0, -1.0])[:, None] * side[None]
        local = torch.from_numpy(
            np.stack([j, np.broadcast_to(sig[..., None, None], j.shape)])
        )
        for e in phase.grade.RATES:
            direct = predicted(local, s, e)[..., 0, :, :, :]
            paired = predicted(ctx, s, e)[..., i, :, :, :]
            error = max(error, float(abs(direct - paired).max()))
    assert error < 1e-9
    return error


def risks(inputs, pair, y, e):
    v = prev.risks(inputs[:-1], pair, y, e)
    ctx = fit.context(pair)
    for arm, views in zip(fit.tilt.ARMS, inputs[-1], strict=True):
        cost = (predicted(ctx, views, e)[..., 1].sum(-1) - y.ravel()) ** 2
        for name, z in zip(("before", "after"), cost, strict=True):
            v["likelihood_" + arm + "_" + name] = (1 - e) * z[:, 0] + e * z[:, 1]
    return v


def marginal(a, e, pi):
    x = (1 - e) * a[:, 0] + e * a[:, 1]
    return pi * x[0] + (1 - pi) * x[1:].mean(0)


def estimate(v, e, y, stage, pi):
    cause = v.sum(-1)
    c = ((cause - np.eye(4)[stage.clip(max=3).ravel()]) ** 2).sum(-1)
    t = (v[..., 1].sum(-1) - y.ravel()) ** 2
    return tuple(
        marginal(a, e, pi).reshape(y.shape + tail)
        for a, tail in ((c, ()), (t, ()), (cause, (4,)))
    )


def events(j, v, stage):
    raw = j.sum(-1)[..., 1:3].clip(min=0)
    revised = v.sum(-1)[..., 1:3]
    mask = (raw > 0).all(-1)
    assert np.array_equal(
        (revised > 0).all(-1), np.broadcast_to(mask, revised.shape[:-1])
    )
    # Relative odds change only exists on shared support.
    shift = np.zeros(revised.shape[:-1])
    ratio = np.log(revised[:, mask]) - np.log(raw[mask])
    shift[:, mask] = ratio[..., 0] - ratio[..., 1]
    a, b = revised[..., 0], revised[..., 1]
    p = np.divide(a, a + b, out=np.full_like(a, 0.5), where=a + b > 0)
    loss = (p - (stage.ravel() == 1)) ** 2
    return (
        marginal(loss, 0.1, 0.5).reshape(stage.shape),
        marginal(shift, 0.1, 0.5).reshape(stage.shape),
        (raw.sum(-1) == 0).sum(0).reshape(stage.shape),
    )


def diagnose(doc, ref, rows, old, new):
    counts = phase.grade.source.grade.score.draws()
    parts = {}
    doc["receivedOnlyMaxError"] = {}
    for key, y, valid, stage in phase.phases():
        ctx = fit.context(rows[key])
        s = new[key]
        doc["receivedOnlyMaxError"][key] = reconstruction(rows[key], s[0])
        oldscore = old[key][0, 1]
        zero = np.zeros_like(oldscore)
        names = {"likelihood_internal_before": s[0, 0]}
        names.update(
            {
                "likelihood_" + arm + "_after": a[1]
                for arm, a in zip(fit.tilt.ARMS, s, strict=True)
            }
        )
        for e in phase.grade.RATES:
            j, _ = fit.tilt.causes.joint(rows[key], e)
            predictions = {k: predicted(ctx, z, e) for k, z in names.items()}
            if e == 0.1:
                ev = {
                    "q": prev.contrast.events(j, zero, stage),
                    "direction_internal": prev.contrast.events(j, oldscore, stage),
                }
                for arm in ("internal", "direct", "permuted"):
                    ev["likelihood_" + arm] = events(
                        j, predictions["likelihood_" + arm + "_after"], stage
                    )
                uncertain = (
                    (j.sum(-1)[..., 1:3] <= 0).any(-1).sum(0).reshape(stage.shape)
                )
            for tag, pi in (("mixture", 0.5), ("clean", 1.0), ("corrupted", 0.0)):
                est = {k: estimate(v, e, y, stage, pi) for k, v in predictions.items()}
                est["weight"] = phase.estimate(j, zero, e, y, stage, pi)
                est["direction_internal_after"] = phase.estimate(
                    j, oldscore, e, y, stage, pi
                )
                est["tilt_internal_after"] = est.pop(PRIMARY)

                def name_of(k):
                    return PRIMARY if k == "tilt_internal_after" else k

                for i, period in enumerate(("usual", "shifted")):
                    name = key + "_" + period
                    p = doc["panels"][tag][name][str(e)]
                    p["phase"] = {}
                    oldp = ref["panels"][tag][name][str(e)]
                    for label, m in (("matched", valid), ("mismatch", ~valid)):
                        sel = m & (np.arange(256) // 128 == i)
                        assert len(p[label]) == len(oldp[label]) + 12
                        for k, r in oldp[label].items():
                            assert abs(r["brier"] - p[label][k]["brier"]) < 1e-12
                        table = phase.panel(
                            est,
                            stage,
                            sel,
                            {k: p[label][name_of(k)] for k in est},
                            counts,
                        )
                        detail = {name_of(k): v for k, v in table.items()}
                        p["phase"][label] = detail
                        for k in ("weight", "direction_internal_after"):
                            assert (
                                detail[k]["byStage"]
                                == oldp["phase"][label][k]["byStage"]
                            )
                        if tag == "mixture" and e == 0.1:
                            take = {k: tuple(a[sel] for a in t) for k, t in ev.items()}
                            c = prev.contrast.compare(stage[sel], take, counts)
                            for k in ("q", "direction_internal"):
                                assert (
                                    c["arms"][k]
                                    == ref["contrast"][name][label]["arms"][k]
                                )
                            c["missingOdds"] = int(
                                uncertain[sel[:, None] & np.isin(stage, [1, 2])].sum()
                            )
                            parts.setdefault(name, {})[label] = c
                    a, b = (
                        p["phase"]["matched"][k]["byStage"] for k in (PRIMARY, "weight")
                    )
                    p["protected"] = all(
                        a[t]["n"] > 0 and a[t]["tool"] <= b[t]["tool"]
                        for t in ("1", "2")
                    )
    assert len(parts) == 6
    return parts


def evaluate(lock):
    root = fit.mem.data.root
    sha = fit.mem.data.seal.sha
    path = root / "rtm-autoresearch-1847-direction.json"
    assert sha(path) == REF and sha(fit.PATH) == lock
    assert sha(prev.fit.PATH) == LOCK and sha(fit.aux.PATH) == prev.contrast.LOCK
    assert sha(fit.tilt.PATH) == phase.LOCK
    ref = json.loads(path.read_text())
    rows, y = fit.mem.inputs()
    with (
        np.load(fit.PATH, allow_pickle=False) as new,
        np.load(prev.fit.PATH, allow_pickle=False) as old,
        np.load(fit.aux.PATH, allow_pickle=False) as aux,
        np.load(fit.tilt.PATH, allow_pickle=False) as tilt,
    ):
        prev.paired_check(old, rows, y)
        for k in ("training", "trainingPhase"):
            np.testing.assert_array_equal(new[k], old[k])

        def verify(f, *args):
            others = (
                prior.ORIGINAL_VERIFY(f, *args),
                *(prior.verify(h, *args) for h in (tilt, aux, old)),
            )
            with patch.object(fit.aux.learn, "inputs", fit.inputs):
                current = prior.verify(new, *args)
            return (*others, current)

        with patch.multiple(base, PRIMARY=PRIMARY, verify=verify, risks=risks):
            doc = base.evaluate(prior.reference.LOCK)
        c = diagnose(doc, ref, rows, old, new)
    success = doc["passesSubset"] and all(
        p["protected"]
        for row in doc["panels"]["mixture"].values()
        for p in row.values()
    )
    return doc | {
        "run": 1850,
        "lock": lock,
        "previous": REF,
        "contrast": c,
        "passesProtected": success,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, allow_nan=False))
