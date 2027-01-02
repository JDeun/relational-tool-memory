"""R1984. Compare the paired effect of training objective across model and direct readouts."""

import json
import sys

import numpy as np
import rtm_carry_delivery_duration_trial as trial
import torch

seal = trial.seal
NAMES = seal.NAMES
KINDS = ("internal", "direct", "mlp")
PRIMARY = seal.SEAL.with_name("rtm-autoresearch-1983-duration-transfer.json")


def contributions(pred, when, y, prob):
    # All policies select the same maximum-impact record if they stop together.
    assert pred.shape[1:] == (len(prob), len(y)) and when.shape == pred.shape[:2]
    assert np.all(prob >= 0) and abs(prob.sum() - 1) < 1e-12
    delta = when[:-1] - when[-1].astype(int)
    ref = np.broadcast_to(pred[-1], pred[:-1].shape)
    np.testing.assert_array_equal(pred[:-1][delta == 0], ref[delta == 0])
    loss = (pred - y) ** 2
    change = (loss[-1] - loss[:-1]).mean(-1)
    return np.stack(
        [
            (delta < 0) @ prob,
            (delta > 0) @ prob,
            (change * (delta < 0)) @ prob,
            (change * (delta > 0)) @ prob,
        ],
        axis=1,
    )


def paired(diffs, weights):
    mask = np.ones(diffs.shape[1:], bool)
    return {
        kind: trial.old.effect(diffs[0] - diffs[i], mask, weights)
        for i, kind in enumerate(KINDS[1:], 1)
    }


def report(lock):
    assert seal.sha(PRIMARY) == lock
    raw = json.loads(PRIMARY.read_text())
    items, key, doc, decisions = seal.load()
    assert key == raw["seal"] and raw["run"] == 1983
    ys = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert seal.sha(path) == raw["sources"][str(v)]["sha256"]
        ys.append(trial.decode(item, trial.panel.b.fresh.read(path), key)[0])
    base, p = seal.source.replay(doc)
    prob = trial.trial.scenarios()[-1]
    labels = [a + "_" + k for a in ("duration", "contrast") for k in KINDS] + [
        "adaptive"
    ]
    indices = [NAMES.index(label) for label in labels]
    losses = []
    contributions_by_history = []
    for i, y in enumerate(np.concatenate(ys)):
        ranks, slots = decisions[i][:, indices]
        pred = seal.source.study.forecast(base, p, i, ranks, slots)[:-2]
        lookup = base["original"][i] ^ seal.source.run.IDS
        contributions_by_history.append(
            contributions(pred[[0, 1, 2, -1]], ranks[[0, 1, 2, -1]][:, lookup], y, prob)
        )
        losses.append(np.einsum("i,ait->at", prob, (pred - y) ** 2, optimize=True))
    values = np.stack(losses, axis=1)
    traces = np.stack(contributions_by_history)
    output = {}
    for index, name in enumerate(("usual", "shifted")):
        s = slice(index * 128, (index + 1) * 128)
        a = values[:, s]
        baseline = raw["panels"][name]["cases"]["mixture"]["brier"]
        np.testing.assert_allclose(
            a.mean((1, 2)), [baseline[k] for k in labels], atol=1e-12, rtol=0
        )
        diff = a[3:6] - a[:3]
        weights = trial.old.draws(198301 + index)
        mask = np.ones((128, 64), bool)
        rows = {}
        for j, kind in enumerate(KINDS):
            v = traces[s, j]
            np.testing.assert_allclose(
                v[:, 2:].sum(1), (a[-1] - a[j]).mean(1), rtol=0, atol=1e-12
            )
            rows[kind] = {
                "objective": trial.old.effect(diff[j], mask, weights),
                "timing": dict(
                    zip(
                        ("earlier", "later", "gainEarlier", "gainLater"),
                        v.mean(0).tolist(),
                        strict=True,
                    )
                ),
            }
        effect = paired(diff, weights)
        output[name] = {
            "arms": rows,
            "differences": effect,
            "pass": all(r["bounds"][0] > 0 for r in effect.values()),
        }
    passed = all(v["pass"] for v in output.values())
    return {
        "run": 1984,
        "source": lock,
        "newTargets": 0,
        "panels": output,
        "pass": passed,
        "predictionMet": not passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False, indent=2))
