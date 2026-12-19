"""R1831. Does ruling out a verified slot improve the final tool prediction?"""

import json

import numpy as np
import rtm_trust_analog_posterior as study
import rtm_trust_analog_score as grade
import torch

mem, trial = study.mem, study.trial
LOCK = "eda74560a8c445e594a4f1e2063ecaf0c288eafc57adf1fe4702ebc3f604af13"
REF = "cfcb36a97f290b4e5e8e2b08783fe84b28cf70bcd63cadc9969fd24e6d4c01a3"
PRIMARY = "internal_value"


def risks(s, cap, var, r, pair, e, y, picks, digest):
    options, before, yes, no = study.predict(s, cap, var, r)
    assert digest == study.digest((before, yes, no))
    np.testing.assert_array_equal(options, picks)
    h = study.policy.strengths(s[:8], cap)
    m, u, _, _ = mem.proj.components(*pair, e)

    def loss(t):
        return (1 - e) * (m.ravel() + t * u[0].ravel() - y.ravel()) ** 2 + e * (
            m.ravel() + t * u[1].ravel() - y.ravel()
        ) ** 2

    # Expose the verification result only after all choices are frozen.
    updated = np.where(study.HIT, yes, no)
    restored = np.where(study.HIT, yes, h[..., None])
    np.testing.assert_array_equal(
        yes[study.HIT.repeat(h.shape[-1], axis=1)], np.tile(h[0], 7)
    )

    def pick(arr, j):
        return np.take_along_axis(arr, options[j, ..., None], axis=2)[..., 0]

    return {
        "value": loss(pick(updated, 0)),
        "max": loss(pick(updated, 1)),
        "nearest": loss(updated[..., 0]),
        "random": np.mean([loss(updated[..., j]) for j in range(7)], 0),
        "unchanged": loss(h),
        "old": loss(pick(restored, 2)),
        "prior": loss(before[..., 0]),
    }


def aggregate(v, pi):
    assert v.shape == (8, 1792)
    return (pi * v[0] + (1 - pi) * v[1:].mean(0)).reshape(256, 7).mean(1)


def panel(values, q, pi, active, valid, counts, ref):
    rows = {k: aggregate(v, pi) for k, v in values.items()}
    rows["weight"] = q
    out = {}
    for label, m in (("matched", valid), ("mismatch", ~valid)):
        sel = active & m
        assert sel.sum() == 64
        out[label] = {
            k: grade.source.grade.compare((v - rows[PRIMARY])[sel], counts)
            | {"brier": float(v[sel].mean())}
            for k, v in rows.items()
        }
        if pi == 0:
            for arm in trial.ARMS:
                for new, old in (("old", "weighted"), ("unchanged", "none")):
                    assert (
                        abs(
                            out[label][arm + "_" + new]["brier"]
                            - ref[label][arm + "_" + old]["brier"]
                        )
                        < 1e-12
                    )
            assert abs(q[sel].mean() - ref[label]["weight"]["brier"]) < 1e-12
    out["passesSubset"] = (
        all(v["better"] for k, v in out["matched"].items() if k != PRIMARY)
        and out["mismatch"]["weight"]["gain"] >= 0
    )
    return out


def evaluate():
    path = mem.data.root / "rtm-autoresearch-1828-verify.json"
    assert mem.data.seal.sha(study.PATH) == LOCK and mem.data.seal.sha(path) == REF
    ref = json.loads(path.read_text())["panels"]
    rows, ytrain = mem.inputs()
    counts = grade.source.grade.score.draws()
    panels = {k: {} for k in ("single", "mixture", "clean")}
    with (
        np.load(study.PATH, allow_pickle=False) as a,
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(mem.PATH, allow_pickle=False) as b,
    ):
        for key, v in study.prepare().items():
            np.testing.assert_array_equal(a[key], v)
        for key, prev, _, y, valid, _ in grade.prior.pools():
            idx = b[key + "Index"]
            pair = rows[key]
            scores = f[key]
            picks = a[key]
            hashes = a[key + "Hashes"]
            for i, (e, cap, var, probs) in enumerate(
                study.states(pair, rows["train"], ytrain, idx)
            ):
                q = grade.source.loss(
                    prev[i, grade.prior.score.NAMES.index("base_weight")], y, e
                )
                for j, prob in enumerate(probs):
                    values = {}
                    for n, arm in enumerate(trial.ARMS):
                        v = risks(
                            scores[n],
                            cap,
                            var,
                            prob,
                            pair,
                            e,
                            y,
                            picks[i, j, n],
                            hashes[i, j, n],
                        )
                        values.update({arm + "_" + k: x for k, x in v.items()})
                    for tag, pi in (
                        (("single", 0.0),)
                        if j == 0
                        else (("mixture", 0.5), ("clean", 1.0))
                    ):
                        for p, phase in enumerate(("usual", "shifted")):
                            name = key + "_" + phase
                            active = np.arange(256) // 128 == p
                            panels[tag].setdefault(name, {})[str(e)] = panel(
                                values, q, pi, active, valid, counts, ref[name][str(e)]
                            )
    return {
        "run": 1831,
        "source": LOCK,
        "previous": REF,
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
            r["passesSubset"]
            for t in ("single", "mixture")
            for v in panels[t].values()
            for r in v.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, indent=2, allow_nan=False))
