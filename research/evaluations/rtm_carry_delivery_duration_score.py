"""R1967. Compare realized-outcome and conditional-benefit training."""

import json
import sys

import numpy as np
import rtm_carry_delivery_contrast_score as old
import rtm_carry_delivery_duration_policy as model
import torch

data = model.data
REF = "c5d096e08f376fa607e02c1e12f7d53d0d9589694c511794f52d58df83008eac"
NAMES = tuple("duration_" + k for k in model.prior.policy.KINDS) + old.NAMES


def load(lock):
    assert data.sha(model.PATH) == lock and len(set(NAMES)) == 52
    doc, base, p, ranks, _ = old.load(model.REF)
    model.targets()
    x = model.prior.policy.batch()[-1]
    with (
        np.load(model.PATH, allow_pickle=False) as f,
        np.load(model.prior.PATH, allow_pickle=False) as ref,
    ):
        assert str(f["contrast"]) == model.REF and str(f["advantage"]) == model.LOCK
        assert str(f["previousAdvantage"]) == str(ref["advantage"])
        for k in (
            "source",
            "reference",
            "schedule",
            "off",
            "names",
            "prompt",
            "ids",
            "checkNames",
            "ordinary",
            "siblings",
            "prior",
        ):
            np.testing.assert_array_equal(f[k], ref[k])
        assert np.isfinite(f["loss"]).all() and np.max(abs(f["checks"])) < 1e-8
        scores = torch.from_numpy(f["scores"])
        assert scores.shape == (6, 384, 254) and scores.isfinite().all()
        choices = model.prior.choose(x[None], scores)
        np.testing.assert_array_equal(choices, f["choice"])
        np.testing.assert_array_equal(
            model.prior.choose(x, torch.zeros_like(scores[0])), f["off"]
        )
    signs = old.prior.direction(model.prior.contrast(scores[0]).numpy(), base)
    return doc, base, p, np.concatenate([choices, ranks]), signs


def report(lock):
    path = data.PATH.with_name("rtm-autoresearch-1964-contrast.json")
    assert data.sha(path) == REF
    raw = json.loads(path.read_text())
    assert raw["source"] == model.REF
    doc, base, p, ranks, signs = load(lock)
    rows, gates = old.prior.evaluate(doc, base, p, ranks, raw, NAMES)
    main = rows["mixture"]["effects"]
    return {
        "run": 1967,
        "development": True,
        "source": lock,
        "reference": REF,
        "newTargets": 0,
        "primary": NAMES[0],
        "rows": rows,
        "signals": signs,
        "gates": gates,
        "pass": all(gates.values()),
        "predictionMet": main["contrast_internal"]["all"]["mean"] > 0
        and min(main["duration_mlp"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
