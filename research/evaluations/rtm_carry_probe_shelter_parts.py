"""R1877. Attribute the fixed fault-branch result under varying delivery rates."""

import json

import numpy as np
import rtm_carry_probe_shelter as study
import torch

prev = study.score.prev
LOCK = "ac6ccb278f71090cebf700be231275f671364764eab2e2d89d9e339de23696d5"
REFERENCE = "3b4a85fd07634a9d3f69182d38ed4a5edcc741a5cdcb94f955d4dff38d5a3dac"


def crossing(a, b):
    if a == b:
        return "all" if a == 0 else None
    if min(a, b) > 0 or max(a, b) < 0:
        return None
    z = a / (a - b)
    assert 0 <= z <= 1 and abs((1 - z) * a + z * b) < 1e-12
    return z


def parts(b, m, c, j):
    mass = ((b - m) + (c - j)) / 2
    conditional = ((b - c) + (m - j)) / 2
    np.testing.assert_allclose(mass + conditional, b - j, atol=1e-12, rtol=0)
    return {"mass": mass, "conditional": conditional, "both": b - j}


def report():
    ref = study.PATH.with_name("rtm-autoresearch-1876-shelter.json")
    sha = prev.b.decoder.sha256_file
    assert sha(ref) == REFERENCE and sha(study.PATH) == LOCK
    old = json.loads(ref.read_bytes())
    with np.load(study.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == study.NAMES and str(f["source"]) == study.LOCK
        p = f["p"].reshape(2, len(study.NAMES), 3, 128, 64)
        later = f["lag"] > 0
    _, _, matched, y, phase, novel = prev.direct.load()
    risk = (p - y) ** 2
    groups = {"later": later, "novel": later & novel[..., None]}
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        groups[k] = later & matched[..., None] & (phase == i)
    draws = prev.paired.draws()
    rows = {}
    for name, loss in zip(
        ("original", "flipped", "mixture"),
        (*risk, 0.9 * risk[0] + 0.1 * risk[1]),
        strict=True,
    ):
        by = parts(
            *(
                loss[study.NAMES.index(k)]
                for k in ("update", "mass", "conditional", "joint")
            )
        )
        result = {
            k: {s: prev.paired.estimate(delta, draws, v) for s, v in groups.items()}
            for k, delta in by.items()
        }
        for key, z in result["both"].items():
            assert z == old["results"][name]["gains"]["update"][key]
        rows[name] = result
    cuts = {}
    for part in ("mass", "conditional", "both"):
        cuts[part] = {}
        for k in groups:
            a, b, m = [r[part][k]["mean"] for r in rows.values()]
            assert abs(m - (0.9 * a + 0.1 * b)) < 1e-12
            cuts[part][k] = crossing(a, b)
    mixture = rows["mixture"]
    fraction = mixture["mass"]["fault"]["mean"] / mixture["both"]["fault"]["mean"]
    low, high = mixture["conditional"]["fault"]["bounds"]
    flip = cuts["both"]["change"]
    ok = (
        fraction >= 0.9
        and mixture["mass"]["fault"]["bounds"][0] > 0
        and low <= 0 <= high
        and isinstance(flip, float)
        and 0.1 < flip < 0.2
        and cuts["both"]["fault"] is None
    )
    return {
        "run": 1877,
        "source": LOCK,
        "reference": REFERENCE,
        "newTargets": 0,
        "development": True,
        "postHoc": True,
        "results": rows,
        "breakEven": cuts,
        "massShare": fraction,
        "predictionMet": bool(ok),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
