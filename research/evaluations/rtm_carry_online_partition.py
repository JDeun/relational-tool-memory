"""R2084. Continuous versus interleaved onset partitions with identical updates."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_compact_trial as previous
import torch

LOCK = "f49afee175017c14380d6b39dc8355ff6f90694fb955cd22ff9f2e149b546eb2"
PATH = previous.PATH.with_name("rtm-autoresearch-2084-partition.npz")
TIMES = PATH.with_name("rtm-autoresearch-2084-times.json")


def run():
    source = previous.PATH.with_suffix(".json")
    assert previous.tree.sha(source) == LOCK
    old = json.loads(source.read_text())
    outputs, baseline, n, budget, times = previous.collect(
        (
            {"buckets": 4, "assign": lambda t: t // 16},
            {"buckets": 4, "assign": lambda t: t % 4},
        )
    )
    result = {
        "run": 2084,
        "source": LOCK,
        "stateBytes": n,
        "fullBytes": budget,
        "lengths": {},
    }
    raw = {}
    for k, truth in zip(previous.LENGTHS, baseline, strict=True):
        raw[str(k)] = p = np.asarray(outputs[k])
        assert p.shape == (*truth.shape[:2], 2, 2, 64)
        pair = previous.compare(p, truth)
        a, b = pair["retain"], pair["forget"]
        result["lengths"][str(k)] = {
            "continuous": a,
            "interleaved": b,
            "close": 10 * n <= budget and a["mean"] <= 0.001 and a["q99"] <= 0.01,
            "improved": a["mean"] < old["lengths"][str(k)]["retain"]["mean"],
            "tail": a["q99"] < b["q99"],
        }
    result["pass"] = all(v["close"] for v in result["lengths"].values())
    result["predictionMet"] = result["pass"] and all(
        v["improved"] and v["tail"] for v in result["lengths"].values()
    )
    return raw, result, times


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        raw, doc, times = run()
    if PATH.exists():
        with np.load(PATH) as f:
            assert set(raw) == set(f.files)
            for k, v in raw.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        with PATH.open("xb") as f:
            np.savez_compressed(f, **raw)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, indent=2)
            f.write("\n")
    doc["raw"] = previous.tree.sha(PATH)
    print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False))
