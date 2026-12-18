"""R1834. Paired pre/post verification evaluation with fixed half-clean prior."""

import json
import sys

import numpy as np
import rtm_trust_analog_learn as learn
import rtm_trust_analog_recovery as recovery
import torch

mem, post, score, grade = learn.mem, learn.study, recovery.score, recovery.grade
PRIMARY = "new_internal_after"


def risks(scores, pair, y, e):
    m, u, _, cap = mem.proj.components(*pair, e)
    h = post.policy.strengths(scores, cap)
    a = m.ravel() - y.ravel()
    loss = (1 - e) * (a + h * u[0].ravel()) ** 2 + e * (a + h * u[1].ravel()) ** 2
    return {
        "new_" + arm + "_" + name: loss[j, k]
        for j, arm in enumerate(learn.ARMS)
        for k, name in enumerate(("before", "after"))
    }


def panel(values, q, pi, active, valid, counts, ref):
    costs = {k: score.aggregate(v, pi) for k, v in values.items()} | {"weight": q}
    out = {}
    for tag, mask in (("matched", valid), ("mismatch", ~valid)):
        m = mask & active
        assert m.sum() == 64
        data = {
            k: grade.source.grade.compare((v - costs[PRIMARY])[m], counts)
            | {"brier": float(v[m].mean())}
            for k, v in costs.items()
        }
        if ref is not None:
            for k, v in ref[tag].items():
                assert abs(data[k]["brier"] - v["brier"]) < 1e-12
        out[tag] = data
    out["passesSubset"] = (
        all(v["better"] for k, v in out["matched"].items() if k != PRIMARY)
        and out["mismatch"]["weight"]["gain"] >= 0
    )
    return out


def verify(f, key, pair, training, ytrain, b, old):
    np.testing.assert_array_equal(f["states"], learn.schedule().numpy())
    np.testing.assert_array_equal(f["order"], learn.exp.order().numpy())
    np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
    assert tuple(f["names"]) == learn.ARMS and tuple(f["sources"]) == (
        learn.LOCK,
        learn.exp.LOCK,
    )
    assert f[key + "Checks"].max() < 1e-8
    for k in learn.exp.KINDS:
        assert f[k + "Trace"].shape == (448,) and np.isfinite(f[k + "Trace"]).all()
        assert f[k + "W"].shape == (24, 8) and f[k + "Grad"] > 0
    x, z, pick = learn.inputs(
        pair, training, ytrain, b[key + "Index"], b[key + "Distance"]
    )
    ref = old[key][:, 1, :, 1]
    np.testing.assert_array_equal(ref, np.broadcast_to(pick, ref.shape))
    predictions = f[key]
    for k in ("direct", "nonlinear"):
        for i, features in enumerate((x, z)):
            v = learn.exp.score(
                None, features.flatten(0, 1), torch.from_numpy(f[k + "W"]), k
            )
            np.testing.assert_allclose(
                v.numpy().reshape(8, -1),
                predictions[learn.ARMS.index(k), i],
                atol=1e-10,
                rtol=0,
            )
    return predictions


def evaluate(lock):
    sha = mem.data.seal.sha
    path = mem.data.root / "rtm-autoresearch-1831-posterior.json"
    assert sha(learn.PATH) == lock and sha(path) == recovery.REF
    assert (
        sha(post.PATH) == learn.LOCK
        and sha(mem.PATH) == learn.exp.LOCK
        and sha(learn.trial.PATH) == post.LOCK
    )
    previous = json.loads(path.read_text())["panels"]
    counts = grade.source.grade.score.draws()
    rows, ytrain = mem.inputs()
    panels = {k: {} for k in ("mixture", "clean", "corrupted")}
    with (
        np.load(post.PATH, allow_pickle=False) as a,
        np.load(learn.trial.PATH, allow_pickle=False) as f,
        np.load(mem.PATH, allow_pickle=False) as b,
        np.load(learn.PATH, allow_pickle=False) as now,
    ):
        for key, prev, _, y, valid, _ in grade.prior.pools():
            pair = rows[key]
            s = verify(now, key, pair, rows["train"], ytrain, b, a)
            old = f[key]
            picks = a[key]
            hashes = a[key + "Hashes"]
            for i, (e, cap, var, probs) in enumerate(
                post.states(pair, rows["train"], ytrain, b[key + "Index"])
            ):
                q = grade.source.loss(
                    prev[i, grade.prior.score.NAMES.index("base_weight")], y, e
                )
                values = risks(s, pair, y, e)
                for n, arm in enumerate(learn.ARMS):
                    v = score.risks(
                        old[n],
                        cap,
                        var,
                        probs[1],
                        pair,
                        e,
                        y,
                        picks[i, 1, n],
                        hashes[i, 1, n],
                    )
                    values.update({arm + "_" + k: x for k, x in v.items()})
                for p, phase in enumerate(("usual", "shifted")):
                    name = key + "_" + phase
                    for tag, pi in (
                        ("mixture", 0.5),
                        ("clean", 1.0),
                        ("corrupted", 0.0),
                    ):
                        ref = previous[tag][name][str(e)] if tag in previous else None
                        out = panel(
                            values,
                            q,
                            pi,
                            np.arange(256) // 128 == p,
                            valid,
                            counts,
                            ref,
                        )
                        panels[tag].setdefault(name, {})[str(e)] = out
                    for m in ("matched", "mismatch"):

                        def costs(tag, m=m, name=name, e=e):
                            return np.array(
                                [
                                    v["brier"]
                                    for v in panels[tag][name][str(e)][m].values()
                                ]
                            )

                        np.testing.assert_allclose(
                            costs("mixture"),
                            0.5 * (costs("clean") + costs("corrupted")),
                            rtol=0,
                            atol=1e-12,
                        )
    return {
        "run": 1834,
        "lock": lock,
        "previous": recovery.REF,
        "development": True,
        "newTargets": 0,
        "primary": PRIMARY,
        "panels": panels,
        "positiveAtTen": {
            t: {
                k: sum(v["0.1"]["matched"][k]["gain"] > 0 for v in by.values())
                for k in (*values, "weight")
            }
            for t, by in panels.items()
        },
        "passesSubset": all(
            r["passesSubset"] for v in panels["mixture"].values() for r in v.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, allow_nan=False))
