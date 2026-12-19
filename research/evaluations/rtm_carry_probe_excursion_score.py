"""R1860. One isolated, non-target check priced before opening any outcomes."""

import json

import numpy as np
import rtm_carry_probe_excursion as study
import rtm_carry_probe_policy_score as prior
import torch

LOCK = "7aacddc64de9f3c448eb6f9b4706f378ea61b3deb7c1c9a56276151499cc7499"
REF = "d8b2a3663e174d37288d9425c36118874aaef4536040a37b82fbcacda32666ed"


def conditional(law, stage):
    causes = law[..., 1:, :].sum(-1)
    a, b = causes[..., 0], causes[..., 1]
    q = np.divide(a, a + b, out=np.full_like(a, 0.5), where=a + b > 0)
    return (q - (stage == 1)[..., None]) ** 2, a + b == 0


def evaluate():
    sha = prior.b.decoder.sha256_file
    path = study.PATH.with_name("rtm-autoresearch-1634-probe.json")
    assert (
        sha(study.PATH) == LOCK
        and sha(prior.study.PATH) == prior.LOCK
        and sha(path) == REF
    )
    ref = json.loads(path.read_text())["policies"]
    with (
        np.load(study.PATH, allow_pickle=False) as f,
        np.load(prior.study.PATH, allow_pickle=False) as raw,
    ):
        for k, v in study.prepare().items():
            np.testing.assert_array_equal(v, f[k])
        np.testing.assert_array_equal(f["steps"], raw["steps"])
        steps = raw["steps"]
        old = raw["actions"]
        weights = f["actions"]
        law = raw["law"]
        names = tuple(raw["names"]) + ("changeVsFault",)
        pred = raw["predictions"]
        np.testing.assert_array_equal(pred, law[..., 1].sum(-1))
    _, _, t, y, phase, novel = prior.direct.load()

    def at(x):
        return np.take_along_axis(x.reshape(384, 64), steps, axis=1)

    y, stage = at(y), at(phase)
    matched = t.reshape(384, 1)
    active = np.isin(stage, [1, 2])
    assert novel.shape == t.shape
    masks = {
        "all": np.ones_like(active),
        "matched": np.broadcast_to(matched, active.shape),
        "unmatched": np.broadcast_to(~matched, active.shape),
        "novel": np.broadcast_to(novel.reshape(384, 1), active.shape),
    }
    for i, name in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        masks[name] = matched & (stage == i)
    draws = prior.paired.draws()

    def estimate(delta, sel):
        return prior.paired.estimate(
            delta.reshape(3, 128, 8), draws, sel.reshape(3, 128, 8)
        )

    results = {}
    for i, key in enumerate(("one", "five")):
        actions = np.concatenate([old, weights[i, :, :, None, :]], axis=2)
        assert actions.shape == (384, 8, 8, 3)
        tool = prior.losses(pred[i : i + 1], y, actions)[0]
        err, absent = conditional(law[i], stage)
        cause = np.einsum("hjak,hjk->ahj", actions, err)
        out = {}
        for j, name in enumerate(names):
            if j < len(names) - 1:
                oldrow = ref[key][name]
                assert abs(oldrow["brier"] - tool[j].mean()) < 1e-12
                np.testing.assert_allclose(
                    tool[j].reshape(3, -1).mean(1), oldrow["panels"], atol=1e-12, rtol=0
                )
            comparisons = {k: estimate(tool[j] - tool[-1], m) for k, m in masks.items()}
            contrasts = {
                k: estimate(cause[j] - cause[-1], m & active)
                for k, m in masks.items()
                if (m & active).any()
            }
            out[str(name)] = {
                "brier": float(tool[j].mean()),
                "toolGain": comparisons,
                "conditionalBrier": float(cause[j][matched & active].mean()),
                "causeGain": contrasts,
                "missing": float(
                    (actions[:, :, j, :] * absent)[matched & active].sum()
                ),
            }
        results[key] = out
    t = results["five"]["tool"]
    g = t["toolGain"]
    check = (
        min(g["all"]["panelSums"]) / 1024 >= 0.0005
        and g["all"]["bounds"][0] > 0
        and all(
            g[k]["mean"] >= 0
            for k in (
                "novel",
                "change",
                "fault",
                "ruleReturn",
                "faultReturn",
                "unmatched",
            )
        )
    )
    return {
        "run": 1860,
        "selection": LOCK,
        "reference": REF,
        "newTargets": 0,
        "development": True,
        "oneStep": True,
        "results": results,
        "pass": bool(check),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, allow_nan=False))
