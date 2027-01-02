"""R906. Remove the provenance-bearing prior after obtaining a verified receipt."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_gap_notice as notice
import torch

score, trial, b = notice.score, notice.trial, notice.b


def prepare():
    old = score.gap.prepare()
    assert old == b.fresh.read(score.ROOT / "rtm-autoresearch-903-inputs.json.gz")
    x = np.asarray([v["x"] for v in old["sets"]])
    change = notice.neutral(x)
    for v, z in zip(
        trial.choice.decode(x)[1:3], trial.choice.decode(change)[1:3], strict=True
    ):
        np.testing.assert_allclose(v, z, rtol=0, atol=1e-12)
    r = trial.choice.decode(change)[0]
    np.testing.assert_allclose(r, 0.5, atol=1e-12, rtol=0)
    rows = [
        d | {"x": value.tolist()} for d, value in zip(old["sets"], change, strict=True)
    ]
    assert all(set(d) == {"x", "version"} for d in rows[4:])
    return old | {"sets": rows, "run": 906}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    src = prepare()
    b.fresh.write(args.output, src)
    print(trial.digest(src))
