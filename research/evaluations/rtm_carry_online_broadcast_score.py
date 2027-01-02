"""R2124. Measure the cost of wider restoration before and after recovery."""

import json
import sys

import numpy as np
import rtm_carry_online_broadcast as trial
import rtm_carry_online_timing as timing
import torch

score = timing.trial.prior.score
model = trial.model


def report(lock):
    assert model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        doc = trial.prepare()
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    with np.load(trial.trace.old.PATH) as f:
        masks = score.masks(f, matched, phase, novel)
    masks["recovered"] = masks["returnedFault"] | masks["returnedRule"]
    assert (
        model.sha(timing.PATH)
        == "ec7fce3328e17fe44eb7f823717deae2ec025d263367a63d1b1a8c9001ad6261"
    )
    q = doc["forecast"]
    with np.load(timing.PATH) as f:
        masks["lag"] = masks["recovered"] & f["lag"].reshape(3, 128, 64)
        check = np.where(np.isin(phase, [3, 4]).reshape(384, 1, 64), q[0], q[1])
        np.testing.assert_array_equal(check, f["forecast"][2])
    names = trial.NAMES
    loss = (q - y.reshape(384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, trial.trace.old.data.WEIGHT).reshape(
        len(q), 3, 128, 64
    )
    draws = score.prior.prev.paired.draws()

    def effect(a, b):
        d = risk[names.index(b)] - risk[names.index(a)]
        return {
            k: score.prior.prev.paired.estimate(d, draws, masks[k])
            for k in ("all", "recovered", "lag", *score.PROTECT)
        }

    controls = ("ordinal", "mlp", "small_last", "off", "base", "exact")
    primary = {k: effect("small", k) for k in (*controls, "old")}
    rows = {k: effect(k, "base") for k in names if k != "base"}
    required = [primary[k]["recovered"] for k in controls]
    lag = primary["old"]["lag"]
    gates = {
        "delay": lag["bounds"][0] > 0,
        "margin": min(e["mean"] for e in required) >= 0.0005,
        "positive": min(e["bounds"][0] for e in required) > 0,
        "overall": min(primary[k]["all"]["mean"] for k in ("base", "exact")) >= -0.0005,
        "protected": min(primary["base"][k]["mean"] for k in ("change", "fault")) >= 0,
    }
    return {
        "run": 2124,
        "source": lock,
        "primary": primary,
        "vsBase": rows,
        "draws": len(draws),
        "gates": gates,
        "pass": all(gates.values()),
        "brier": dict(zip(names, risk.mean((1, 2, 3)).tolist(), strict=True)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
