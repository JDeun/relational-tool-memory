"""R1634. One-step paired intervention comparisons, never a sequential rollout."""

import numpy as np
import rtm_carry_duration_score as paired
import rtm_carry_probe_policy as study
import rtm_cause_mixture_score as direct
import torch

LOCK = "5ba350a023a22f8641454545542f1f133ff6e97a8f787656cad33c1c3603394a"
b = study.b


def losses(p, y, actions):
    # Sample one action according to the policy. Do not ensemble its three outputs.
    return np.einsum("hjak,ehjk->eahj", actions, (p - y[None, :, :, None]) ** 2)


def report():
    assert b.decoder.sha256_file(study.PATH) == LOCK
    with np.load(study.PATH, allow_pickle=False) as data:
        assert (
            str(data["source"]) == study.LOCK
            and tuple(data["names"]) == study.study.NAMES
        )
        steps, p, actions = data["steps"], data["predictions"], data["actions"]
        np.testing.assert_array_equal(data["errors"], [0.01, 0.05])
    _, _, t, y, phase, novel = direct.load()

    def at(a):
        return np.take_along_axis(a.reshape(384, 64), steps, axis=-1)

    stage = at(phase)
    matched = t.reshape(384, 1)
    masks = {
        "all": np.ones_like(stage, dtype=bool),
        "stable": stage == 0,
        "changeMatched": (stage == 1) & matched,
        "faultMatched": (stage == 2) & matched,
        "returnedRuleMatched": (stage == 3) & matched,
        "returnedFaultMatched": (stage == 4) & matched,
        "unmatched": np.broadcast_to(~matched, stage.shape),
    }
    if novel.shape == t.shape:
        masks["novel"] = np.broadcast_to(novel.reshape(384, 1), stage.shape)
    loss = losses(p, at(y), actions)
    assert loss.shape == (2, 7, 384, 8)
    weights = paired.draws()

    def compare(delta):
        return {
            name: paired.estimate(
                delta.reshape(3, 128, 8), weights, z.reshape(3, 128, 8)
            )
            for name, z in masks.items()
        }

    rows = {}
    for error, risks in zip(("one", "five"), loss, strict=True):
        table = {}
        for name, z in zip(study.study.NAMES, risks, strict=True):
            table[name] = {
                "brier": float(z.mean()),
                "panels": z.reshape(3, -1).mean(1).tolist(),
                "versusSame": compare(risks[0] - z),
                "versusSeparate": compare(risks[4] - z),
            }
        rows[error] = table
    gains = rows["one"]["separate"]["versusSame"]["all"]
    change = {
        k: compare(u - v) for k, u, v in zip(study.study.NAMES, *loss, strict=True)
    }
    return {
        "run": 1634,
        "source": LOCK,
        "newTargets": 0,
        "reusedTargets": steps.size,
        "histories": len(steps),
        "oneStep": True,
        "policies": rows,
        "fiveVsOne": change,
        "predictionMet": gains["bounds"][0] > 0
        and min(gains["panelSums"]) > 0
        and rows["one"]["tool"]["versusSeparate"]["all"]["mean"] > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
