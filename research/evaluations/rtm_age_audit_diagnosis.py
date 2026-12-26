"""R1563. Reconstruct the four states implied by stored Qwen and direct signals."""

import numpy as np
import rtm_age_audit_prefix_score as scoring
import torch

study = scoring.study
cause = study.cause
seal = study.seal
EARLY = "aff17ac844c43b8a5eff75d384ab833bae9a532c0388cdab316465c1a11e7411"
LATE = scoring.diag.LOCK
PATH = seal.root / "rtm-autoresearch-1563-diagnosis.json.gz"


def recover(z, prob, signal):
    joint = cause.update(z, signal)
    q = prob[..., None, None]
    mixed = q * joint + (1 - q) * joint.flip(-3)
    mass = mixed.sum(-1)
    a = mass[..., 1:3].sum(-1)
    fault = torch.where(a > 0, cause.divide(mass[..., 2], a), 0.5)
    return mixed[..., 1].sum(-1), mass, fault


def run():
    data = scoring.grader.read(study.train.channel.PATH, study.train.SOURCE)
    states = scoring.prior.load(cause.STATES)
    z = torch.tensor(states["held"]["states"], dtype=torch.float64)
    prob = study.train.encode(data["held"])[2]
    off, m0, f0 = recover(z, prob, torch.zeros_like(prob))
    values = {"off": {"mass": m0.tolist(), "fault": f0.tolist()}}
    for kind, path, lock, num, transform in (
        ("late", cause.PATH, LATE, 1556, cause.encoder),
        ("early", study.PATH, EARLY, 1561, study.encoder),
    ):
        doc = scoring.grader.read(path, lock)
        assert doc["states"] == cause.STATES
        scoring.grader.verify(doc, data, cause.combine, num, transform(states))
        np.testing.assert_allclose(off.numpy(), doc["off"], rtol=0, atol=1e-12)
        for k in ("internal", "conditional", "episode", "relation"):
            s = torch.tensor(doc["signals"][k], dtype=torch.float64)
            pred, mass, fault = recover(z, prob, s)
            np.testing.assert_allclose(
                pred.numpy(), doc["predictions"][k], rtol=0, atol=1e-12
            )
            torch.testing.assert_close(
                mass[..., [0, 3]], m0[..., [0, 3]], rtol=0, atol=0
            )
            torch.testing.assert_close(
                mass[..., 1:3].sum(-1), m0[..., 1:3].sum(-1), rtol=0, atol=1e-12
            )
            assert fault.min() >= 0 and fault.max() <= 1
            values[kind + "_" + k] = {"mass": mass.tolist(), "fault": fault.tolist()}
    return {
        "run": 1563,
        "states": cause.STATES,
        "early": EARLY,
        "late": LATE,
        "paths": values,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    out = run()
    seal.b.fresh.write(PATH, out)
    assert seal.b.fresh.read(PATH) == out
    print(seal.sha(PATH))
