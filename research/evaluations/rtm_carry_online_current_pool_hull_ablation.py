"""R2612–2615. Do the hindsight gains require an internal read after verification?"""

import json
import sys
from contextlib import redirect_stdout

import rtm_carry_online_current_pool_hull as hull
import torch

score = hull.score
REF = "1eb1eed28022803c246ff24064a22da56db0df3a3b9c38c815a7d74380193ac8"
BASIC = ("none", "full", "common", "trace_mlp")
DIRECT = (*BASIC, "direct", "mlp6", "mlp64", "mixed")
UNION = (*DIRECT, *hull.INTERNAL)
SIZES = {"basic": len(BASIC), "direct": len(DIRECT), "union": len(UNION)}


def difference(large, small):
    low = max(0.0, large["lower"] - small["upper"])
    high = large["upper"] - small["lower"]
    assert low <= high + 1e-12
    return [low, max(0.0, high)]


def report(replay, lock):
    path = hull.train.PATH.with_name("rtm-autoresearch-2611-hull.json")
    assert hull.prev.stable.model.sha(path) == lock == REF
    old = json.loads(path.read_text())
    assert old["reference"] == hull.REF and tuple(old["order"]) == hull.EXTENDED
    assert set(hull.EXTENDED) == set(BASIC) | set(hull.INTERNAL)
    assert len(set(UNION)) == 14
    forecasts, ref, y = hull.prepare(replay, hull.REF)
    profiles = {}
    for name, (pred, keys, n) in forecasts.items():
        r = hull.diagnostics(
            pred, keys, ref["profiles"][name]["brier"], y, order=UNION, sizes=SIZES
        )
        before = old["profiles"][name]
        assert n == before["prefixes"] and before["targets"] == r["targets"]
        assert r["controls"] == before["controls"]
        r["prefixes"] = n
        r["margins"] = {}
        for key in keys:
            extended = before["rows"]["extended/" + key]
            basic, direct, union = [r["rows"][k + "/" + key] for k in SIZES]
            r["margins"][key] = {
                "internalOnBasic": difference(extended, basic),
                "internalOnDirect": difference(union, direct),
                "directOnBasic": difference(direct, basic),
                "directOnExtended": difference(union, extended),
            }
        profiles[name] = r
    return {
        "run": 2615,
        "reference": lock,
        "order": UNION,
        "sizes": SIZES,
        "profiles": profiles,
        "hindsight": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
