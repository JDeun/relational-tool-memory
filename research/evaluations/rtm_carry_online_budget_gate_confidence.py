"""R5159. Learn separate decisions for weak and strong prior odds."""

import json

import numpy as np
import rtm_carry_online_budget_gate_ternaryfit as fit
import torch

from research.runtime.rtm_ternary_phase_trust import ConfidencePhaseTrust

REG = "68c1ee9b1ed83560d0f3f4ebb4ea1757820a65ee"
LOCK = "7d3d98abd6cef83d097052cb31fb7799ebb1cf177c3a523b8294a611cbd1f32b"
basis = fit.basis


def evaluate(penalty=None):
    source = basis.t.path("5156-gate-ternaryfit.json")
    calibration = basis.t.path("5155-gate-ternary.json")
    assert basis.t.sha(source) == LOCK and basis.t.sha(calibration) == fit.LOCK
    prev, frozen = [json.loads(p.read_text()) for p in (source, calibration)]
    meta, panels = fit.ternary.load()
    assert prev["keys"] == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    for common, *_ in panels:
        centered = common[:, 5]
        assert (common[common[:, 3] == 0, 6] == 0).all()
        state = ConfidencePhaseTrust.state(common)
        assert torch.equal(state % 12, fit.ternary.Gate.state(common))
        assert torch.equal(state >= 12, (centered <= -0.5) | (centered >= 0.5))
    results = {}
    for i, arm in enumerate(basis.ARMS):
        r = fit.evaluate(
            panels, i, arm, main, prev, frozen, ConfidencePhaseTrust, penalty
        )
        old = prev["results"][arm]
        assert r["means"]["previous"] == old["means"]["internal"]
        for mode in basis.MODES[:6]:
            for new, earlier in zip(
                r["weights"][mode], old["weights"][mode], strict=True
            ):
                assert all(new[k] == earlier[k] for k in ("train", "held", "cuts"))
                assert set(new["train"]).isdisjoint(new["held"])
                assert np.shape(new["logits"]) == (24, 9, 6)
        r["lessWorstLoss"] = (
            r["worst"]["internal"] < old["worst"]["internal"] - fit.previous.TOL
        )
        r["beatsBoth"] = all(
            r["averages"]["internal"] > r["averages"][m] + fit.previous.TOL
            for m in ("direct", "off")
        )
        results[arm] = r
    for mode in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][mode], results["Gemma4388"]["panels"][mode]
        )
    return prev, results


def report():
    prev, results = evaluate()
    return {
        "run": 5159,
        "registration": REG,
        "source": LOCK,
        "keys": prev["keys"],
        "controls": fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
