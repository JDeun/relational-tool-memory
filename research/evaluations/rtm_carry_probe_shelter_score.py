"""R1876. Does leaving the entire fault branch alone improve delayed risk?"""

import json
import sys

import numpy as np
import rtm_carry_probe_shelter as study
import torch

prev = study.score.prev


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
    reference = study.PATH.with_name("rtm-autoresearch-1874-reopen.json")
    assert (
        prev.b.decoder.sha256_file(reference)
        == "424f911a413dfaa787e9b3a74dfbec41ceaf8738cbddcc64e4510f636710c9d8"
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
            if key == "joint":
                continue
            delta = loss[j] - loss[study.NAMES.index("joint")]
            by[key] = {
                k: prev.paired.estimate(delta, draws, v)
                for k, v in groups.items()
                if key in ("update", "keep", "fixed")
                or k in ("later", "change", "fault")
            }
            by[key]["panels"] = (
                np.where(later, delta, 0).sum((1, 2)) / later.sum((1, 2))
            ).tolist()
        rows[name] = {"gains": by, "laterBrier": means}
    test = rows["mixture"]["gains"]
    passed = (
        min(min(r["panels"]) for r in test.values()) >= 0.0005
        and all(test[k]["later"]["bounds"][0] > 0 for k in ("keep", "update", "fixed"))
        and rows["original"]["gains"]["keep"]["later"]["mean"] >= -0.0005
        and all(
            test["keep"][k]["mean"] >= 0
            for k in ("novel", "change", "fault", "ruleReturn", "faultReturn")
        )
    )
    predicted = test["update"]["fault"]["mean"] > 0 > test["update"]["change"]["mean"]
    return {
        "run": 1876,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "pass": bool(passed),
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
