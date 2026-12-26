"""R5163. Replace the extra confidence bit with elapsed time at equal table size."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_elapsed as elapsed
import torch

from research.runtime.rtm_ternary_phase_trust import ElapsedPhaseTrust

REG = elapsed.REG
LOCK = "8f4ba0e72a44bb7d07ac382edf2db21f47c97de84b2c42fe64400fbf194cf0f7"
basis = elapsed.basis
fit = elapsed.confidence.fit


def expand(folder, checks, panels):
    result = []
    for i, (common, idx, read, group, b, c) in enumerate(panels):
        b2, c2 = elapsed.load(folder, checks, i)
        for x, y in ((b2, b), (c2, c)):
            assert (x.sum(0) - y).abs().max() < 1e-12
        # Zero and two represent [0,1] and [2,infinity). The gate only uses >=2.
        extended = torch.cat(
            [
                torch.cat((common, common.new_full((len(common), 1), a)), 1)
                for a in (0, 2)
            ]
        )
        targets = group.clone()
        targets[:, 0] += len(common)
        both = torch.cat((group, targets))
        assert torch.equal(extended[both[:, 0], :7], common[group[:, 0]].repeat(2, 1))
        assert torch.equal(
            ElapsedPhaseTrust.state(extended).reshape(2, -1)[1] - 12,
            fit.ternary.Gate.state(common),
        )
        result.append(
            (extended, idx.repeat(2, 1), read, both, b2.flatten(0, 1), c2.flatten(0, 1))
        )
    return result


def report(folder):
    p = basis.t.path("5162-gate-elapsed.json")
    assert basis.t.sha(p) == LOCK
    ref = json.loads(p.read_text())
    previous = basis.t.path("5161-gate-coupled.json")
    calibrated = basis.t.path("5155-gate-ternary.json")
    assert basis.t.sha(previous) == elapsed.LOCK == ref["source"]
    assert basis.t.sha(calibrated) == fit.LOCK
    prev, frozen = [json.loads(f.read_text()) for f in (previous, calibrated)]
    meta, panels = fit.ternary.load()
    assert (
        prev["keys"]
        == ref["keys"]
        == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    )
    data = expand(folder, ref["checks"], panels)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for i, arm in enumerate(basis.ARMS):
        old = prev["results"][arm]
        r = fit.evaluate(
            data,
            i,
            arm,
            main,
            prev,
            frozen,
            ElapsedPhaseTrust,
            elapsed.coupled.penalty,
            unsplit=panels,
        )
        assert r["checked"] == 72 and max(r["checks"]) < 1e-12
        for mode in basis.MODES[:6]:
            for new, prior in zip(
                r["weights"][mode], old["weights"][mode], strict=True
            ):
                assert all(new[k] == prior[k] for k in ("train", "held", "cuts"))
                assert len(set(new["train"])) == 8 and set(new["train"]).isdisjoint(
                    new["held"]
                )
                assert np.shape(new["logits"]) == (24, 9, 6)
                assert abs(new["trace"][0] - prior["trace"][0]) < 1e-12
        assert r["means"]["previous"] == old["means"]["internal"]
        r["lessWorstLoss"] = (
            r["worst"]["internal"] < old["worst"]["internal"] - fit.previous.TOL
        )
        r["beatsOdds"] = (
            r["averages"]["internal"] > r["averages"]["odds"] + fit.previous.TOL
        )
        results[arm] = r
    for mode in ("direct", "relationOff", "mlp", "untied", "fixed", "odds"):
        np.testing.assert_array_equal(
            results["Qwen4388"]["panels"][mode], results["Gemma4388"]["panels"][mode]
        )
    return {
        "run": 5163,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "controls": fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))
