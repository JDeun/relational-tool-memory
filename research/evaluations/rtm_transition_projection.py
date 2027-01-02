"""R988. Resolve cause error into target-sensitive and orthogonal components."""

import json

import numpy as np
import rtm_transition_score as score
import torch


def decompose(a, b, truth, y):
    pa, pb = a.sum(-1), b.sum(-1)
    np.testing.assert_array_equal(pa == 0, pb == 0)
    q = np.divide(a[..., 1], pa, out=np.zeros_like(pa), where=pa > 0)
    d = q - q.mean(-1, keepdims=True)
    sq = (d * d).sum(-1)

    def dot(x, y):
        return (x * y).sum(-1)

    def term(e):
        return np.divide(dot(d, e) ** 2, sq, out=np.zeros_like(sq), where=sq > 0)

    x, z, r = dot(pa, q), dot(pb, q), dot(truth, q)
    first, second = pa - truth, pb - truth
    cause = dot(first, first) - dot(second, second)
    parallel = term(first) - term(second)
    aligned = parallel * sq
    cross = 2 * (z - x) * (y - r)
    np.testing.assert_allclose(aligned, (x - r) ** 2 - (z - r) ** 2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        aligned + cross, (x - y) ** 2 - (z - y) ** 2, rtol=0, atol=1e-12
    )
    return {
        "cause": cause,
        "parallel": parallel,
        "orthogonal": cause - parallel,
        "aligned": aligned,
        "cross": cross,
        "target": aligned + cross,
        "unsupported": (dot(pa, truth) == 0).astype(float),
    }


def report():
    mass = score.verify()
    direct = score.aligned.direct
    _, _, t, y, phase, _ = direct.load()
    truth = np.eye(3)[np.where(phase > 2, 0, phase)]
    parts = decompose(mass["independent"], mass["learned"], truth, y)
    root = score.model.root
    previous = json.loads((root / "rtm-autoresearch-985-transfer.json").read_bytes())[
        "results"
    ]["learned"]
    split = json.loads((root / "rtm-autoresearch-987-split.json").read_bytes())[
        "results"
    ]["causeOnly"]
    data = {
        k: {
            "panels": v.mean((1, 2)).tolist(),
            "phases": direct.phases.gain_groups(
                -v, np.zeros_like(v), t, direct.phases.phase_masks(phase)
            ),
        }
        for k, v in parts.items()
    }
    np.testing.assert_allclose(
        data["cause"]["panels"], previous["causeGain"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        data["target"]["panels"],
        [split["panels"][str(i)]["gain"] for i in direct.phases.IDS],
        rtol=0,
        atol=1e-12,
    )
    for key, field in [("cause", previous["causePhases"]), ("target", split["phases"])]:
        for name, item in field.items():
            np.testing.assert_allclose(
                data[key]["phases"][name]["matched"],
                item["matched"],
                rtol=0,
                atol=1e-12,
            )
    return {
        "run": 988,
        "inputs": score.DIGEST,
        "heldTargets": y.size,
        "newTargets": 0,
        "unsupported": int(parts["unsupported"].sum()),
        "terms": data,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    score.model.b.decoder.print_report(report())
