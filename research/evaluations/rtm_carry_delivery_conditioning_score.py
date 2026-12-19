"""R2011. Separate direction, magnitude and confirmed delivery status after hardening."""

import json

import numpy as np
import rtm_carry_delivery_conditioning as policy
import torch

model = policy.model
trial = policy.trial.trial
LOCK = "b968f69cab6486364716d9285514ea60fc17ce9b6bbf2bba4d7fe5dbab76757c"


def optimize(direction, cost):
    assert cost >= 0
    if cost == 0:
        assert direction == 0
        return {"alpha": 0.0, "upper": 0.0}
    a = float(np.clip(direction / (2 * cost), 0.0, 1.0))
    upper = float(a * direction - a * a * cost)
    assert upper >= max(direction - cost, 0) - 1e-15
    return {"alpha": a, "upper": upper}


def report():
    ref = model.PATH.with_name("rtm-autoresearch-2009-endpoint-score.json")
    assert (
        model.sha(ref)
        == "c596d2ac98088fbd50b1eabb22d532f832e63312ec6c03bdae3fcd6bd47b9b3c"
    )
    assert model.sha(policy.PATH) == LOCK
    prev = json.loads(ref.read_text())
    with np.load(policy.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == policy.trial.LOCK
        p, hard, replay = f["forecast"]
        loc = f["slot"].astype(int)
    paths, _, _, old, pred, positions = policy.trial.load()
    np.testing.assert_array_equal(old, p)
    np.testing.assert_array_equal(pred[-1], replay)
    np.testing.assert_array_equal(positions[-1], loc)
    y, masks = trial.evidence()
    wrong = (((paths[..., None] >> np.maximum(loc - 1, 0)) & 1) == 1) & (loc != 0)
    draws = trial.prior.paired.draws()

    def effect(a):
        return trial.prior.paired.estimate(a, draws, masks["all"])

    cases = {}
    for case, w in trial.prior.WEIGHTS.items():
        rows = {}
        changes = []
        for key, v in (("hard", hard), ("replay", replay)):
            d = v - p
            assert (d[loc == 0] == 0).all()
            gain = (p - y) ** 2 - (v - y) ** 2
            diff = trial.average(
                np.stack([gain, 2 * d * (y - p), d**2, gain * wrong, gain * ~wrong]), w
            )
            a, b, c, e, f = diff
            np.testing.assert_allclose(b - c, a, rtol=0, atol=1e-14)
            np.testing.assert_allclose(e + f, a, rtol=0, atol=1e-14)
            changes.append(a)
            rows[key] = {
                "gain": effect(a),
                "direction": effect(b),
                "cost": effect(c),
                "wrong": effect(e),
                "correct": effect(f),
                "scale": [
                    optimize(i.mean(), j.mean()) for i, j in zip(b, c, strict=True)
                ],
            }
        earlier = prev["cases"][case]["rows"]["posterior"]["toolGain"]
        np.testing.assert_allclose(
            rows["replay"]["gain"]["panelSums"],
            earlier["panelSums"],
            rtol=0,
            atol=1e-11,
        )
        rows["replayVsHard"] = effect(changes[1] - changes[0])
        cases[case] = rows
    mix = cases["mixture"]
    expected = sum(x < 0 for x in mix["hard"]["gain"]["panelSums"]) >= 2 and all(
        min(v["upper"] for v in mix[k]["scale"]) < 0.0005 for k in ("hard", "replay")
    )
    return {
        "run": 2011,
        "newTargets": 0,
        "development": True,
        "source": LOCK,
        "cases": cases,
        "predictionMet": expected,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))
