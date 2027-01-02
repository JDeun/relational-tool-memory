"""R1866. Within the next interval only, what does one check buy?"""

import json
import sys

import numpy as np
import rtm_carry_probe_fork as fork
import torch

prev = fork.policy.previous


def windows(steps):
    n = len(steps)
    assert steps.shape == (n, 8) and (np.diff(steps, axis=-1) > 0).all()
    assert (steps >= 0).all() and (steps < 64).all()
    hit = np.zeros((n, 64), bool)
    hit[np.arange(n)[:, None], steps] = True
    time = np.arange(64)
    last = np.maximum.accumulate(np.where(hit, time, -1), axis=-1)
    lag = np.where(last >= 0, time - last, -1)
    return hit, lag


def report(lock):
    sha = prev.b.decoder.sha256_file
    assert sha(fork.PATH) == lock and sha(fork.policy.PATH) == fork.LOCK
    with (
        np.load(fork.PATH, allow_pickle=False) as f,
        np.load(fork.policy.PATH, allow_pickle=False) as ref,
    ):
        assert str(f["source"]) == fork.LOCK and tuple(f["names"]) == fork.MODES
        np.testing.assert_array_equal(f["steps"], ref["steps"])
        hits, lag = windows(f["steps"])
        choices = f["choices"]
        np.testing.assert_array_equal(choices[0], ref["choices"][0])
        np.testing.assert_array_equal(choices[0], choices[-1])
        a = f["law"]
        np.testing.assert_array_equal(a[0], ref["law"][0])
        assert a.shape == (4, 384, 64, 3, 2) and np.isfinite(a).all() and a.min() >= 0
        np.testing.assert_allclose(a.sum((-1, -2)), 1.0, rtol=0, atol=1e-12)
        for v in a[1:]:
            np.testing.assert_array_equal(v[lag < 0], a[0][lag < 0])
        law = a.reshape(4, 3, 128, 64, 3, 2)
    _, basechecks = prev.load()
    np.testing.assert_array_equal(hits.reshape(basechecks.shape), basechecks)
    _, _, matched, y, phase, novel = prev.direct.load()
    lag = lag.reshape(y.shape)
    later = lag > 0
    assert later.sum() == 15746 and (lag == 0).sum() == 3072
    masks = {
        "current": lag == 0,
        "later": later,
        "novel": later & novel[..., None],
        "unmatched": later & ~matched[..., None],
        "early": later & (lag <= 4),
        "middle": (lag > 4) & (lag <= 16),
        "late": lag > 16,
    }
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        masks[k] = later & matched[..., None] & (phase == i)
    active = matched[..., None] & np.isin(phase, [1, 2])
    masses = law[..., 1:, :].sum(-1)
    total = masses.sum(-1)
    q = np.divide(masses[..., 0], total, out=np.full_like(total, 0.5), where=total > 0)
    cause = (q - (phase == 1)) ** 2
    risk = (law[..., 1].sum(-1) - y) ** 2
    draws = prev.paired.draws()
    rows = {}
    for name, i, j in (
        ("changeVsFault", 0, 1),
        ("limited", 0, 2),
        ("retainTool", 3, 0),
        ("retainCause", 3, 1),
        ("retainLimited", 3, 2),
    ):
        dt = risk[i] - risk[j]
        dc = cause[i] - cause[j]
        by = {k: prev.paired.estimate(dt, draws, v) for k, v in masks.items()}
        why = {
            k: prev.paired.estimate(dc, draws, masks[k] & active)
            for k in ("current", "later", "novel", "early", "change", "fault")
        }
        panels = (np.where(later, dt, 0).sum((1, 2)) / later.sum((1, 2))).tolist()
        rows[name] = {"tool": by, "cause": why, "laterPanels": panels}
    for metric in ("tool", "cause"):
        for key in rows["retainTool"][metric]:
            for k, z in (
                ("changeVsFault", "retainCause"),
                ("limited", "retainLimited"),
            ):
                np.testing.assert_allclose(
                    rows[k][metric][key]["mean"]
                    + rows["retainTool"][metric][key]["mean"],
                    rows[z][metric][key]["mean"],
                    atol=1e-12,
                    rtol=0,
                )
    row = rows["changeVsFault"]
    tool = row["tool"]
    why = row["cause"]["later"]
    passed = (
        why["bounds"][0] > 0
        and tool["later"]["bounds"][0] > 0
        and min(row["laterPanels"]) >= 0.0005
        and all(
            tool[k]["mean"] >= 0
            for k in (
                "current",
                "novel",
                "change",
                "fault",
                "ruleReturn",
                "faultReturn",
            )
        )
    )
    return {
        "run": 1866,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "undefined": int(((total == 0) & active).sum()),
        "results": rows,
        "predictionMet": bool(why["mean"] > 0 and tool["later"]["mean"] < 0.0005),
        "pass": bool(passed),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
