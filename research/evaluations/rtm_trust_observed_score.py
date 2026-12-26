"""R1237 and R1239. Attribute unavailable information and score observed policies."""

import json

import numpy as np
import rtm_trust_observed as trial
import torch

score, b, study = trial.score, trial.b, trial.study
root, plan, earlier, base, past = (
    score.root,
    score.plan,
    score.earlier,
    score.base,
    score.past,
)
LOCK = "639a6a8a1f09a63d7ef630e5d7da9949087d1fd56f279f6ee1b146bab3998bb0"


def hidden(old, z, mass, y, phase):
    compare = earlier.prev.study.compare
    prior = json.loads((root / "rtm-autoresearch-1236-status.json").read_bytes())
    assert prior["source"] == trial.facts.LOCK
    cuts = np.array(study.CUTS)
    labels = np.minimum(phase[:, cuts - 1], 3).astype(int)
    visible = np.repeat(np.array(old["firstDifference"]["active"]), 2)[:, None] < cuts
    active = np.isin(labels, [1, 2])
    assert np.array_equal(active[::2], active[1::2])
    baseline, stats = score.metrics_for(z, y, phase)
    result = {}
    for exact in (False, True):
        tag = "_exact" if exact else "_0.1"

        def conditional(name, hard=exact):
            return trial.facts.apply(mass, trial.facts.GROUPS[name], labels, hard)

        stage = conditional("stage")
        cause = conditional("cause")
        rows = {}
        gains = {}
        for k, mask in (
            ("visible", visible),
            ("hidden", ~visible),
            ("stage", np.zeros_like(visible)),
            ("cause", np.ones_like(visible)),
        ):
            v = z.copy()
            v[:, 16:] = np.where(mask[..., None, None, None], cause, stage).reshape(
                128, 48, 4, 2
            )
            if k == "visible":
                for i, t in enumerate(old["firstDifference"]["active"]):
                    np.testing.assert_allclose(
                        v[2 * i, :t], v[2 * i + 1, :t], rtol=0, atol=1e-10
                    )
            cost, metrics = score.metrics_for(v, y, phase)
            gains[k] = baseline - cost
            rows[k] = {
                "gain": compare(gains[k], True),
                "other": {
                    j: stats[j] - metrics[j] for j in ("cause", "fault", "returned")
                },
            }
            if k in ("stage", "cause"):
                assert (
                    abs(gains[k].mean() - prior["arms"][k + tag]["tool"]["gain"])
                    < 1e-10
                )
        np.testing.assert_allclose(
            gains["cause"] + gains["stage"],
            gains["visible"] + gains["hidden"],
            rtol=0,
            atol=1e-12,
        )
        for k in ("visible", "hidden"):
            rows[k]["increment"] = compare(gains[k] - gains["stage"], True)
        result[tag[1:]] = rows
    return {
        "run": 1237,
        "privileged": True,
        "source": trial.facts.LOCK,
        "newTargets": 0,
        "activeHidden": (active & ~visible).sum(0).tolist(),
        "activeVisible": (active & visible).sum(0).tolist(),
        "results": result,
    }


def inputs():
    doc = b.fresh.read(trial.PATH)
    assert study.digest(doc) == LOCK and doc == trial.prepare()
    old, z, mass = trial.original()
    aligned = base.link(None, score.study.surf.DIRECT)
    utility = past.link(None, score.study.study.DIRECT)
    more = b.fresh.read(earlier.prior.PATH)
    ref = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert (
        study.digest(old) == earlier.prev.LOCK
        and study.digest(more) == ref["forecasts"]
    )
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    controls = {}
    for name, rec in ref["arms"].items():
        data = more if name in earlier.prior.NAMES else old
        x = np.array([v[name]["joint"] for v in data["paths"]])
        loss = (x[:, :, :, 1].sum(2) - y) ** 2
        assert abs(loss.mean() - rec["tool"]) < 1e-12
        controls[name] = loss

    original = np.asarray([row["active"]["joint"] for row in old["paths"]])
    baseline, stats = score.metrics_for(original, y, phase)
    np.testing.assert_array_equal(baseline, controls["active"])
    for source in (aligned, utility):
        for tag, paths in source["paths"].items():
            metric, cut = tag.split("_")
            if metric != "active":
                continue
            cut = int(cut)
            for name in source["signals"]:
                for branch in "BCD":
                    value = baseline.copy()
                    p = np.asarray([row[name][branch]["p"] for row in paths])
                    value[:, cut:] = (p - y[:, cut:]) ** 2
                    controls[f"{name}_{cut}_{branch}"] = value
    history = b.fresh.read(score.study.PATH)
    assert study.digest(history) == score.LOCK
    for k, joint in history["forecasts"].items():
        controls[k] = score.metrics_for(np.array(joint), y, phase)[0]
    outcomes = {
        k: score.metrics_for(np.array(v["joint"]), y, phase)
        for k, v in doc["forecasts"].items()
    }
    controls.update({k: values[0] for k, values in outcomes.items()})
    return old, z, mass, y, phase, controls, stats, outcomes


def report():
    old, z, mass, y, phase, controls, stats, outcomes = inputs()
    baseline = controls["active"]
    results = {}
    compare = earlier.prev.study.compare
    for k, (cost, metrics) in outcomes.items():
        refs = {name: l for name, l in controls.items() if k != name}
        strongest = min(refs, key=lambda key: refs[key].mean())
        checks = {name: compare(ref - cost, True) for name, ref in refs.items()}
        diag = {
            key: stats[key] - metrics[key] for key in ("cause", "fault", "returned")
        }
        results[k] = {
            "scores": metrics,
            "vsZero": diag,
            "best": strongest,
            "vs": checks,
            "contribution": (
                (baseline - cost).reshape(128, 4, 16).mean((0, 2)) / 4
            ).tolist(),
            "pass": all(v["pass"] for v in checks.values()) and min(diag.values()) >= 0,
        }

    return {
        "run": 1239,
        "source": LOCK,
        "results": results,
        "pairs": 64,
        "newTargets": 0,
        "primary": "mode",
        "pass": results["mode"]["pass"],
        "diagnostic": hidden(old, z, mass, y, phase),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
