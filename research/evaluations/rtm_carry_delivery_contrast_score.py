"""R1964. Compare jointly trained response differences to sealed timing controls."""

import json
import sys

import numpy as np
import rtm_carry_delivery_contrast_policy as model
import rtm_carry_delivery_paired_bound as bound
import torch

prior = bound.study
data = model.data
NAMES = tuple("contrast_" + k for k in model.policy.KINDS) + prior.NAMES


def load(lock):
    assert data.sha(model.PATH) == lock and len(set(NAMES)) == 46
    doc, base, p, ranks, _ = prior.load()
    x = model.policy.batch()[-1]
    with (
        np.load(model.PATH, allow_pickle=False) as f,
        np.load(model.old.PATH, allow_pickle=False) as ref,
    ):
        assert str(f["prior"]) == model.paired.center.REF
        for k in (
            "source",
            "advantage",
            "reference",
            "schedule",
            "off",
            "names",
            "prompt",
            "ids",
            "checkNames",
            "ordinary",
        ):
            np.testing.assert_array_equal(f[k], ref[k])
        assert np.isfinite(f["loss"]).all() and np.max(abs(f["checks"])) < 1e-8
        np.testing.assert_array_equal(f["siblings"], model.INDEX.numpy())
        scores = torch.from_numpy(f["scores"])
        assert scores.shape == (6, 384, 254) and scores.isfinite().all()
        choices = model.choose(x[None], scores)
        np.testing.assert_array_equal(choices, f["choice"])
        np.testing.assert_array_equal(
            model.choose(x, torch.zeros_like(scores[0])), f["off"]
        )
    signs = prior.direction(model.contrast(scores[0]).numpy(), base)
    return doc, base, p, np.concatenate([choices, ranks]), signs


def report(lock):
    path = data.PATH.with_name("rtm-autoresearch-1961-paired.json")
    assert data.sha(path) == bound.SCORE
    raw = json.loads(path.read_text())
    assert raw["source"] == prior.LOCK
    doc, base, p, ranks, signs = load(lock)
    rows, gates = prior.evaluate(doc, base, p, ranks, raw, NAMES)
    main = rows["mixture"]["effects"]
    return {
        "run": 1964,
        "development": True,
        "source": lock,
        "reference": bound.SCORE,
        "newTargets": 0,
        "primary": NAMES[0],
        "rows": rows,
        "signals": signs,
        "gates": gates,
        "pass": all(gates.values()),
        "predictionMet": main["paired_internal"]["all"]["mean"] > 0
        and min(main["adaptive"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
