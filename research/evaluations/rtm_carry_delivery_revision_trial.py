"""R1988. Independent test for propagation under equal marginal error rates."""

import json
import sys

import numpy as np
import rtm_carry_delivery_duration_difference as difference
import rtm_carry_delivery_revision_frozen as frozen
import torch

trial = difference.trial
seal = trial.seal


def grade(values, weights):
    mask = np.ones(values.shape[-2:], bool)
    effects = {}
    gains = {}
    for k, (joint, solo, omit, clean, wrong) in zip(
        trial.trial.CASES, values, strict=True
    ):
        gains[k] = solo - joint
        np.testing.assert_allclose(clean + wrong, gains[k], rtol=0, atol=2e-14)
        effects[k] = {
            "brier": {
                "joint": float(joint.mean()),
                "solo": float(solo.mean()),
                "omit": float(omit.mean()),
            },
            "gain": trial.old.effect(gains[k], mask, weights),
            "correct": trial.old.effect(clean, mask, weights),
            "incorrect": trial.old.effect(wrong, mask, weights),
        }
    paired = trial.old.effect(gains["persistent"] - gains["iid20"], mask, weights)
    passed = (
        effects["persistent"]["gain"]["mean"] > 0
        and effects["iid20"]["gain"]["mean"] < 0
        and paired["bounds"][0] > 0
    )
    return {"cases": effects, "paired": paired, "pass": passed}


def report(lock):
    assert seal.sha(difference.PRIMARY) == lock
    raw = json.loads(difference.PRIMARY.read_text())
    items, key, _, choices = seal.load()
    assert raw["run"] == 1983 and raw["seal"] == key
    record, base, p, solo, ranks = frozen.prepare()
    frozen.verify(record)
    np.testing.assert_array_equal(
        record["decisions"], choices[:, :, seal.NAMES.index("adaptive")]
    )
    ys = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == raw["sources"][str(v)]["sha256"]
        arc = trial.panel.b.fresh.read(path)
        assert arc["publication"] == raw["sources"][str(v)]["publication"]
        ys.append(trial.decode(item, arc, key)[0])
    q = trial.trial.scenarios()
    scores = []
    for i, y in enumerate(np.concatenate(ys)):
        pred, flag = frozen.study.forecasts(base, p, solo, i, ranks)
        loss = (pred - y) ** 2
        gain = loss[1] - loss[0]
        terms = np.stack(
            [*loss, gain * (flag == 0)[:, None], gain * (flag == 1)[:, None]]
        )
        scores.append(np.einsum("ci,ait->cat", q, terms, optimize=True))
    scores = np.stack(scores, axis=2)
    assert scores.shape == (8, 5, 256, 64)
    result = {}
    for j, k in enumerate(("usual", "shifted")):
        r = grade(scores[:, :, 128 * j : 128 * (j + 1)], trial.old.draws(198301 + j))
        for name, row in r["cases"].items():
            ref = raw["panels"][k]["cases"][name]["brier"]
            np.testing.assert_allclose(
                [row["brier"]["joint"], row["brier"]["omit"]],
                [ref["adaptive"], ref["mixture"]],
                atol=1e-12,
                rtol=0,
            )
        result[k] = r
    return {
        "run": 1988,
        "source": lock,
        "forecasts": str(record["forecasts"]),
        "newTargets": 0,
        "panels": result,
        "pass": all(x["pass"] for x in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False, indent=2))
