"""R1874. Score the actual losses under two deliveries and their 90/10 mixture."""

import json
import sys

import numpy as np
import rtm_carry_probe_reopen as study
import torch

prev = study.source.study.prev


def load(lock):
    sha = prev.b.decoder.sha256_file
    assert (
        sha(study.PATH) == lock
        and sha(study.source.study.fork.PATH) == study.source.LOCK
    )
    with (
        np.load(study.PATH, allow_pickle=False) as f,
        np.load(study.source.study.fork.PATH, allow_pickle=False) as old,
    ):
        assert (
            tuple(f["names"]) == study.NAMES and str(f["source"]) == study.source.LOCK
        )
        np.testing.assert_array_equal(f["steps"], old["steps"])
        _, lag = study.source.study.windows(f["steps"])
        p, u = f["p"], f["u"]
        assert p.shape == (2, 6, 384, 64) and 0 <= p.min() <= p.max() <= 1
        np.testing.assert_allclose(u.sum(0), 1.0, atol=1e-11, rtol=0)
        ref, masked = old["law"][[0, -1], ..., 1].sum(-1)
        np.testing.assert_array_equal(p[0, 3], ref)
        for i in range(2):
            np.testing.assert_allclose(p[i, 4], masked, atol=1e-12, rtol=0)
            for j in (1, 2):
                np.testing.assert_array_equal(p[i, 0][lag == 0], p[i, j][lag == 0])
            np.testing.assert_allclose(
                p[i, :, lag < 0], ref[lag < 0, None] + np.zeros(6), rtol=0, atol=1e-12
            )
        return p.reshape(2, 6, 3, 128, 64), u, lag.reshape(3, 128, 64)


def report(lock):
    p, u, lag = load(lock)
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
    for name, loss in zip(
        ("original", "flipped", "mixture"), (*risk, mixed), strict=True
    ):
        by = {}
        for j, key in enumerate(study.NAMES[1:], 1):
            delta = loss[j] - loss[0]
            by[key] = {
                k: prev.paired.estimate(delta, draws, v)
                for k, v in groups.items()
                if key == "keep" or k in ("check", "later")
            }
            by[key]["panels"] = (
                np.where(later, delta, 0).sum((1, 2)) / later.sum((1, 2))
            ).tolist()
        rows[name] = {
            "gains": by,
            "laterBrier": dict(
                zip(study.NAMES, loss[:, later].mean(1).tolist(), strict=True)
            ),
        }
    test = rows["mixture"]["gains"]
    passed = (
        min(min(r["panels"]) for r in test.values()) >= 0.0005
        and all(test[k]["later"]["bounds"][0] > 0 for k in ("keep", "first", "max"))
        and rows["original"]["gains"]["keep"]["later"]["mean"] >= -0.0005
        and all(
            test["keep"][k]["mean"] >= 0
            for k in ("novel", "change", "fault", "ruleReturn", "faultReturn")
        )
    )
    predicted = rows["flipped"]["gains"]["keep"]["later"]["mean"] > 0 and all(
        test[k]["later"]["mean"] > 0 for k in ("first", "max")
    )
    reopens = []
    for v in u:
        # u increases as the original delivery gains support under new observations.
        w = 0.1 / (0.1 + 0.8 * v)
        reopens.append(
            int(((np.diff(w, axis=1) < -1e-12) & later.reshape(384, 64)[:, 1:]).sum())
        )
    return {
        "run": 1874,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "trustIncreases": reopens,
        "pass": bool(passed),
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
