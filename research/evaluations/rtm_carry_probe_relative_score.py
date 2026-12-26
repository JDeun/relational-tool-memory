"""R1879. Assess fault protection based on relative likelihood of competing causes."""

import json
import sys

import numpy as np
import rtm_carry_probe_relative as study
import torch

prev = study.prev


def report(lock):
    assert prev.b.decoder.sha256_file(study.PATH) == lock
    doc = study.prepare()
    with np.load(study.PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    p = doc["p"].reshape(2, len(study.NAMES), 3, 128, 64)
    lag = doc["lag"]
    _, _, matched, y, phase, novel = prev.direct.load()
    risk = (p - y) ** 2
    mixed = 0.9 * risk[0] + 0.1 * risk[1]
    later = lag > 0
    assert later.sum() == 15746
    groups = {
        "later": later,
        "check": lag == 0,
        "novel": later & novel[..., None],
        "unmatched": later & ~matched[..., None],
    }
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        groups[k] = later & matched[..., None] & (phase == i)
    draws = prev.paired.draws()
    rows = {}
    reference = study.PATH.with_name("rtm-autoresearch-1876-shelter.json")
    assert (
        prev.b.decoder.sha256_file(reference)
        == "3b4a85fd07634a9d3f69182d38ed4a5edcc741a5cdcb94f955d4dff38d5a3dac"
    )
    old = json.loads(reference.read_bytes())
    for name, loss in zip(
        ("original", "flipped", "mixture"), (*risk, mixed), strict=True
    ):
        by = {}
        means = dict(zip(study.NAMES, loss[:, later].mean(1).tolist(), strict=True))
        for k, v in old["results"][name]["laterBrier"].items():
            assert abs(means[k] - v) < 1e-12
        for j, key in enumerate(study.NAMES):
            if key == "relative":
                continue
            delta = loss[j] - loss[study.NAMES.index("relative")]
            by[key] = {
                k: prev.paired.estimate(delta, draws, v)
                for k, v in groups.items()
                if key in ("update", "keep", "fixed", "mass")
                or k in ("later", "change", "fault")
            }
            by[key]["panels"] = (
                np.where(later, delta, 0).sum((1, 2)) / later.sum((1, 2))
            ).tolist()
        rows[name] = {"gains": by, "laterBrier": means}
    test = rows["mixture"]["gains"]
    passed = (
        min(min(r["panels"]) for r in test.values()) >= 0.0005
        and all(
            test[k]["later"]["bounds"][0] > 0
            for k in ("keep", "update", "fixed", "mass")
        )
        and rows["original"]["gains"]["keep"]["later"]["mean"] >= -0.0005
        and all(
            test["keep"][k]["mean"] >= 0
            for k in ("novel", "change", "fault", "ruleReturn", "faultReturn")
        )
    )
    predicted = (
        test["update"]["fault"]["mean"] > 0
        and rows["flipped"]["gains"]["mass"]["change"]["mean"] > 0
        and min(min(r["panels"]) for r in test.values()) < 0.0005
    )
    assert len(test) == 17
    rates = doc["rate"][0, 0].reshape(lag.shape)
    return {
        "run": 1879,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "protection": {k: float(rates[v].mean()) for k, v in groups.items()},
        "pass": bool(passed),
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
