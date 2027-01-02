"""Descriptive error audit for the two original sets of early-exit traces."""

import json

import numpy as np
import rtm_repair_memodaybudgetexit_data as earlier
import rtm_repair_memodaynewexit_data as data


def risks(ep, raw, truth):
    selected = ep["choice"]
    target = truth["target"]
    polarities = truth["truth"]
    local = polarities[np.arange(64), :, selected]
    wrong = np.broadcast_to((selected != truth["source"])[:, None], target.shape)
    disagreement = polarities[:, :, 0] != polarities[:, :, 1]
    if not np.array_equal((local != target), wrong & disagreement):
        raise ValueError("The two-source decomposition did not hold")
    stop = raw["early"][3].astype(bool)
    before = raw["pred"][1] == target
    after = raw["pred"][3] == target
    if ((after != before) & ~stop).any():
        raise ValueError("Change outside an early exit")

    def report(mask):
        take = stop & mask
        return {
            "requests": int(mask.sum()),
            "stops": int(take.sum()),
            "earlyCorrect": int((take & after).sum()),
            "fullCorrectOnStops": int((take & before).sum()),
            "correctOnChosenText": int((take & (raw["pred"][3] == local)).sum()),
            "gains": int((take & ~before & after).sum()),
            "losses": int((take & before & ~after).sum()),
            "totalCorrect": int((mask & after).sum()),
        }

    return {
        "correctSource": report(~wrong),
        "wrongButSameAnswer": report(wrong & ~disagreement),
        "wrongAndConflicting": report(wrong & disagreement),
    }


def main():
    results = {}
    for d, base in ((earlier, 8941), (data, 8948)):
        ep = d.read(base + 1)
        truth = d.labels()
        results[base] = {
            name: risks(ep, d.read(base + 2 + m), truth)
            for m, name in enumerate(d.MODELS)
        }
    print(
        json.dumps(
            {
                "analysis": "Post hoc. Correctness of selected reports is known to the evaluator only.",
                "sets": results,
            }
        )
    )


if __name__ == "__main__":
    main()
