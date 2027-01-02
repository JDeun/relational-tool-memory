"""R977. Check causal prefixes and compare eight-reply schedules by phase."""

import numpy as np
import rtm_recovery_verification as policy
import torch

b, trial, run = policy.b, policy.trial, policy.run
DIGEST = "76fbafc3554c5fd3ab8c3053015f0f09536cf24c2085aa65381aa8c6fff61de8"


def divergence(steps, replies):
    assert steps.shape == replies.shape == (4, 2, 16, 8)
    assert np.isin(replies, [0, 1]).all() and (np.diff(steps, axis=-1) > 0).all()
    assert steps.min() >= 0 and steps.max() < 64
    diff = replies[:, 0] != replies[:, 1]
    common = diff.cumsum(-1) - diff == 0
    np.testing.assert_array_equal(steps[:, 0][common], steps[:, 1][common])
    return np.where(diff, steps[:, 0], 64).min(-1)


def summarize(delta, phase):
    draws = np.random.default_rng(93701).integers(16, size=(50000, 4, 16))
    idx = (np.arange(4)[None, :, None], draws)
    result = {}
    masks = {
        "all": np.ones_like(phase, bool),
        "rule": phase == 1,
        "fault": phase == 2,
        "ruleReturn": phase == 3,
        "faultReturn": phase == 4,
    }
    for name, m in masks.items():
        counts = m.sum((1, 3))
        sums = np.where(m, delta, 0).sum((1, 3))
        assert (counts > 0).all()
        bounds = np.quantile(
            sums[idx].sum((1, 2)) / counts[idx].sum((1, 2)), [0.025, 0.975]
        )
        result[name] = {
            "gain": float(sums.sum() / counts.sum()),
            "bounds": bounds.tolist(),
            "families": (sums.sum(1) / counts.sum(1)).tolist(),
        }
    g = result["all"]
    result["pass"] = (
        g["gain"] >= 0.0005
        and min(*g["families"], g["bounds"][0]) > 0
        and min(result[k]["gain"] for k in ("ruleReturn", "faultReturn")) > 0
        and min(result[k]["gain"] for k in ("rule", "fault")) >= -0.0005
    )
    return result


def report():
    locked = b.fresh.read(policy.archive)
    assert trial.digest(locked) == DIGEST
    doc, key = run.published()
    assert locked["source"] == key and locked["extra"] == trial.digest(
        b.fresh.read(policy.base.opportunity.raw)
    )

    def pair(x):
        return np.asarray(x).reshape(2, 4, 16, -1).swapaxes(0, 1)

    labels, phases, flags = [], [], []
    for v in run.versions:
        item = doc["entries"][str(v)]
        y, t, _ = run.signed.decode(
            v, item, b.fresh.read(run.target(v)), key, run.twins.active
        )
        labels.append(y[:16])
        phases.append(t[:16])
        flags.append(item["matched"][:16])
    y, phase, match = pair(labels), pair(phases), pair(flags)
    diff = y[:, 0] != y[:, 1]
    assert diff.sum() == 451 and match.sum() == 64
    outcomes, loss = {}, {}
    for name in ("original", *policy.NAMES):

        def field(k, name=name):
            return pair([[cell[name][k] for cell in group] for group in locked["sets"]])

        p = field("p")
        assert p.shape == y.shape and 0 <= p.min() <= p.max() <= 1
        first = divergence(field("steps"), field("replies"))
        unseen = np.arange(64) < first[..., None]
        np.testing.assert_array_equal(p[:, 0][unseen], p[:, 1][unseen])
        assert np.isin(phase[:, 0][np.arange(64) == first[..., None]], [1, 2]).all()
        loss[name] = (p - y) ** 2
        matched = {
            k: float(loss[name][match & (phase == j)].mean())
            for j, k in enumerate(
                ("before", "rule", "fault", "ruleReturn", "faultReturn")
            )
        }
        outcomes[name] = {
            "brier": float(loss[name].mean()),
            "matched": matched,
            "covered": int((diff & ~unseen).sum()),
        }
    assert outcomes["original"]["covered"] == 193
    effects = {
        k: summarize(val - loss["normal"], phase)
        for k, val in loss.items()
        if k != "normal"
    }
    return {
        "run": 977,
        "newTargets": 0,
        "inputs": DIGEST,
        "policies": outcomes,
        "vs": effects,
        "pass": effects["original"]["pass"] and effects["value"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
