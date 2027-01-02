"""Exercise the new scorer against R4920 only, without any access to new outcomes."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_transfer_matrix as dev
import rtm_carry_online_budget_wait_score as score
import torch

f = score.forecast


def report():
    docs, labels = dev.archive()
    old = json.loads(f.WEIGHTS.read_text())
    panels = []
    series = []
    peak = prefix = 0.0
    with patch.object(f, "value", f.old.value):
        for i, (doc, pair) in enumerate(zip(docs, labels, strict=True)):
            dev.duration.check(i, dev.ROOT)
            with np.load(dev.duration.path(i)) as z:
                values = z["values"]
            record = f.commitment(i, doc, values)
            panel, jack = score.evaluate(i, doc, pair, record, values)
            for a, arm in enumerate(f.CANDIDATES):
                for m, mode in enumerate(f.LEARNED):
                    expected = old["scores"][arm][mode]["panels"][4 + i]
                    actual = [
                        panel["rows"][key.split("/", 1)[1]]["means"][a][m]
                        for key in old["keys"][24:]
                    ]
                    peak = max(peak, float(abs(np.subtract(expected, actual)).max()))
            prefix = max(prefix, record["prefixMax"])
            panels.append(panel)
            series.append(jack)
            print(i, peak, prefix, file=sys.stderr, flush=True)
    assert peak < 1e-12
    result = score.aggregate(panels, series)
    json.dumps(result, allow_nan=False)
    return {
        "archive": dev.SHA,
        "registration": f.value.REG,
        "weights": f.LOCK,
        "peak": peak,
        "prefix": prefix,
        "replayed": 4 * 24 * 3 * 11,
        "comparisons": len(result["tests"]),
        "maxJackknifeError": max(p["maxError"] for p in panels),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
