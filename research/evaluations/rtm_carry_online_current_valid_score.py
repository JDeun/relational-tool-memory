"""R2135. Contrast validity and recovery with separate privileged diagnostics."""

import json
import sys

import numpy as np
import rtm_carry_online_current_valid as valid
import torch

previous = valid.states.prefix.previous
model = valid.model
REQUIRED = ("old", "mlp", "direct", "up", "down", "belief", "relationOff", "exact")


def report(lock):
    assert model.sha(valid.PATH) == lock
    with np.load(valid.PATH) as f:
        doc = valid.prepare(*map(str, f["source"]))
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    prev = previous.validate(str(doc["source"][1]))
    with np.load(previous.previous.timing.PATH) as f:
        ref = f["forecast"][2]
    names = (*valid.NAMES, "old", "relationOff", "base", "exact", "C")
    q = np.stack(
        [
            *doc["forecast"],
            *(
                prev[previous.NAMES.index(k)]
                for k in ("internal", "relationOff", "base", "exact")
            ),
            ref,
        ]
    )
    risk, masks = previous.risks(q)
    draws = previous.score.prior.prev.paired.draws()
    primary = {
        k: previous.contrast(risk[names.index(k)] - risk[0], draws, masks)
        for k in (*REQUIRED, "base")
    }
    checks = previous.gates(primary, REQUIRED)
    d = risk[-1] - risk[names.index("oracle")]
    other = previous.contrast(d, draws, masks)
    matched = previous.score.prior.prev.source.direct.load()[2]
    other["mismatch"] = previous.score.prior.prev.paired.estimate(
        d, draws, np.broadcast_to(~matched[..., None], d.shape)
    )
    return {
        "source": lock,
        "run": 2135,
        "draws": len(draws),
        "primary": primary,
        "oracleOverC": other,
        "gates": checks,
        "pass": all(checks.values()),
        "brier": dict(zip(names, risk.mean((1, 2, 3)).tolist(), strict=True)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
