"""R987. Isolate the effect of trusting the inferred cause and its conditional forecast."""

import json

import numpy as np
import rtm_transition_score as score
import torch


def split(a, b):
    pa, pb = a.sum(-1), b.sum(-1)
    np.testing.assert_array_equal(pa == 0, pb == 0)

    def conditional(x, p):
        return np.divide(x[..., 1], p, out=np.zeros_like(p), where=p > 0)

    qa, qb = conditional(a, pa), conditional(b, pb)
    return {
        "independent": (pa * qa).sum(-1),
        "learned": (pb * qb).sum(-1),
        "causeOnly": (pb * qa).sum(-1),
        "conditionalOnly": (pa * qb).sum(-1),
    }


def decompose(loss):
    a, b = loss["independent"], loss["learned"]
    c, d = loss["causeOnly"], loss["conditionalOnly"]
    parts = {"cause": ((a - c) + (d - b)) / 2, "conditional": ((a - d) + (c - b)) / 2}
    np.testing.assert_allclose(sum(parts.values()), a - b, atol=1e-12, rtol=0)
    return parts


def report():
    mass = score.verify()
    direct = score.aligned.direct
    pred = split(mass["independent"], mass["learned"])
    _, controls = score.aligned.verify()
    _, _, t, y, phase, novel = direct.load()
    np.testing.assert_allclose(
        controls["removed"], pred["independent"], atol=1e-10, rtol=0
    )
    losses = {k: (p - y) ** 2 for k, p in pred.items()}
    parts = decompose(losses)
    ref = json.loads(
        (score.model.root / "rtm-autoresearch-985-transfer.json").read_bytes()
    )["results"]["learned"]
    np.testing.assert_allclose(
        sum(parts.values()).mean((1, 2)),
        [ref["panels"][str(k)]["gain"] for k in direct.phases.IDS],
        atol=1e-12,
        rtol=0,
    )
    extra = {
        k: ((v - y) ** 2).mean((1, 2))
        for k, v in (
            controls
            | {"uniform": mass["uniform"][..., 1].sum(-1), "learned": pred["learned"]}
        ).items()
    }
    results = {
        name: direct.compare(pred[name], controls["removed"], y, t, phase, novel, extra)
        for name in ("causeOnly", "conditionalOnly")
    }
    contributions = {
        k: {
            "panels": v.mean((1, 2)).tolist(),
            "phases": direct.phases.gain_groups(
                -v, np.zeros_like(v), t, direct.phases.phase_masks(phase)
            ),
        }
        for k, v in parts.items()
    }
    return {
        "run": 987,
        "inputs": score.DIGEST,
        "heldTargets": y.size,
        "newTargets": 0,
        "results": results,
        "contributions": contributions,
        "pass": results["causeOnly"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    score.model.b.decoder.print_report(report())
