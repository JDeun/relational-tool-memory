"""R1883. Compare temporal attention against frozen-logic and retrained controls."""

import json
import sys

import numpy as np
import rtm_carry_probe_temporal as study
import torch

prev = study.source.prev
REF = "9ec2d7b899195efb749f86ae3a3c3206f09c062c68c0f613aa88b337f237e71f"


def load(lock):
    assert (
        study.sha(study.PATH) == lock
        and study.sha(study.source.PATH) == study.HELD
        and study.sha(study.train.PATH) == study.TRAIN
    )
    with (
        np.load(study.PATH, allow_pickle=False) as f,
        np.load(study.source.PATH, allow_pickle=False) as old,
    ):
        assert str(f["source"]) == study.TRAIN and str(f["held"]) == study.HELD
        assert (
            tuple(f["names"]) == study.KINDS
            and tuple(old["names"]) == study.source.NAMES
        )
        assert f["weights"].shape == (5, 2, 8, 8) and f["loss"].shape == (5, 64)
        assert np.isfinite(f["weights"]).all() and np.isfinite(f["loss"]).all()
        assert f["checks"].shape == (6,) and np.max(np.abs(f["checks"])) < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        lag = f["lag"]
        np.testing.assert_array_equal(lag, old["lag"])
        later = lag > 0
        assert later.sum() == 15746
        stored = old["p"].reshape(2, 18, 3, 128, 64).swapaxes(0, 1)
        # As registered, the new intervention is applied only after a check.
        pred = np.repeat(stored[:1], len(study.KINDS), axis=0)
        pred[:, :, later] = f["predictions"]
        assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
        return dict(
            zip(
                study.KINDS + study.source.NAMES,
                np.concatenate([pred, stored]),
                strict=True,
            )
        ), later


def groups(later, matched, phase, novel):
    output = {
        "later": later,
        "novel": later & novel[..., None],
        "unmatched": later & ~matched[..., None],
    }
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        output[k] = later & matched[..., None] & (phase == i)
    return output


def grade(pred, later, matched, y, phase, novel, primary, baselines, previous):
    masks = groups(later, matched, phase, novel)
    draws = prev.paired.draws()
    risk = {k: (p - y) ** 2 for k, p in pred.items()}
    rows = {}
    for ix, name in enumerate(("original", "flipped", "mixture")):
        loss = {
            k: r[ix] if ix < 2 else 0.9 * r[0] + 0.1 * r[1] for k, r in risk.items()
        }
        means = {k: float(v[later].mean()) for k, v in loss.items()}
        for k, v in previous["results"][name]["laterBrier"].items():
            assert abs(means[k] - v) < 1e-12
        by = {}
        for k, v in loss.items():
            if k == primary:
                continue
            delta = v - loss[primary]
            by[k] = {
                s: prev.paired.estimate(delta, draws, m)
                for s, m in masks.items()
                if k in baselines or s == "later"
            }
            by[k]["panels"] = (
                np.where(later, delta, 0).sum((1, 2)) / later.sum((1, 2))
            ).tolist()
        rows[name] = {"gains": by, "laterBrier": means}
    test = rows["mixture"]["gains"]
    passed = (
        min(min(v["panels"]) for v in test.values()) >= 0.0005
        and all(test[k]["later"]["bounds"][0] > 0 for k in baselines)
        and all(
            test["keep"][k]["mean"] >= 0
            for k in ("change", "fault", "ruleReturn", "faultReturn", "novel")
        )
        and rows["original"]["gains"]["keep"]["later"]["mean"] >= -0.0005
    )
    return rows, bool(passed)


def report(lock):
    pred, later = load(lock)
    path = study.PATH.with_name("rtm-autoresearch-1879-relative.json")
    assert study.sha(path) == REF and len(pred) == 23
    old = json.loads(path.read_bytes())
    rows, passed = grade(
        pred,
        later,
        *prev.direct.load()[2:],
        "internal",
        ("update", "keep", "direct", "mixed"),
        old,
    )
    test = rows["mixture"]["gains"]
    predicted = (
        test["update"]["fault"]["mean"] > 0 and min(test["direct"]["panels"]) < 0.0005
    )
    return {
        "run": 1883,
        "source": lock,
        "previous": REF,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "pass": passed,
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
