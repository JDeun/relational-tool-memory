"""R1862. Check real losses under the model-based expected regret allowance."""

import json

import numpy as np
import rtm_carry_probe_allowance as study
import torch

prev, prior = study.prev, study.prev.prior
LOCK = "55639a7f3241be3cddbd5bca8e4a38121ee3b5283990f908cb7c5d60ac7b6af4"
REFERENCE = "4ca2bf106340319bfd7b432fe8fbe714790301ee3eddf89d1b1fca0bde12d75a"


def report():
    sha = prior.b.decoder.sha256_file
    path = study.PATH.with_name("rtm-autoresearch-1860-excursion.json")
    assert (
        sha(path) == REFERENCE
        and sha(study.PATH) == LOCK
        and sha(prior.study.PATH) == prior.LOCK
    )
    with (
        np.load(study.PATH, allow_pickle=False) as f,
        np.load(prior.study.PATH, allow_pickle=False) as raw,
        np.load(prev.study.PATH, allow_pickle=False) as old,
    ):
        for k, v in study.prepare().items():
            np.testing.assert_array_equal(f[k], v)
        np.testing.assert_array_equal(f["steps"], raw["steps"])
        steps = f["steps"]
        actions = np.stack(
            [raw["actions"][:, :, 6], old["actions"][1], *f["actions"]], axis=2
        )
        law = raw["law"][1]
        p = raw["predictions"][1]
    _, _, t, y, phase, novel = prior.direct.load()

    def at(x):
        return np.take_along_axis(x.reshape(384, 64), steps, axis=1)

    stage = at(phase)
    matched = t.reshape(384, 1)
    active = np.isin(stage, [1, 2])
    tool = prior.losses(p[None], at(y), actions)[0]
    err, undefined = prev.conditional(law, stage)
    cause = np.einsum("hjak,hjk->ahj", actions, err)
    masks = {
        "all": np.ones_like(active),
        "matched": np.broadcast_to(matched, active.shape),
        "unmatched": np.broadcast_to(~matched, active.shape),
        "novel": np.broadcast_to(novel.reshape(384, 1), active.shape),
    }
    for i, name in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        masks[name] = matched & (stage == i)
    draws = prior.paired.draws()

    def estimate(delta, mask):
        return prior.paired.estimate(
            delta.reshape(3, 128, 8), draws, mask.reshape(3, 128, 8)
        )

    result = {}
    reference = json.loads(path.read_text())["results"]["five"]
    for i, name in enumerate(("tool", "changeVsFault", "repriced", "limited")):
        tg = {k: estimate(tool[i] - tool[-1], m) for k, m in masks.items()}
        cg = {
            k: estimate(cause[i] - cause[-1], m & active)
            for k, m in masks.items()
            if (m & active).any()
        }
        result[name] = {
            "brier": float(tool[i].mean()),
            "conditionalBrier": float(cause[i][matched & active].mean()),
            "toolGain": tg,
            "causeGain": cg,
            "changed": int(np.any(actions[:, :, i] != actions[:, :, -1], -1).sum()),
            "undefined": float((actions[:, :, i] * undefined)[matched & active].sum()),
        }
        if i < 2:
            for metric in ("brier", "conditionalBrier"):
                assert abs(result[name][metric] - reference[name][metric]) < 1e-12
        if name in ("tool", "repriced"):
            result[name]["pass"] = bool(
                min(tg["all"]["panelSums"]) / 1024 >= 0.0005
                and tg["all"]["bounds"][0] > 0
                and all(
                    tg[k]["mean"] >= 0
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
        "run": 1862,
        "actions": LOCK,
        "reference": REFERENCE,
        "newTargets": 0,
        "oneStep": True,
        "development": True,
        "results": result,
        "pass": result["tool"]["pass"] and result["repriced"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
