"""R1574. Bound selective retention even with per-request knowledge of the answer."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_corners as trial
import rtm_carry_limits as fixed
import torch

LOCK = "b7d6721a562d8327028829b3749634a91e77c7a48f5db4c96cbbd4657040d312"
BASE = "242f3c90ee6059c419657c6f55689c72951cf24bb304d2d82fd910518d5d40cf"
b, root = trial.b, trial.root


def run(folder):
    doc = b.fresh.read(trial.PATH)
    assert trial.prior.digest(doc) == LOCK and trial.prepare(folder) == doc
    path = root / "rtm-autoresearch-1572-limits.json"
    assert b.decoder.sha256_file(path) == BASE
    old = json.loads(path.read_bytes())
    _, _, streams = fixed.sources(folder)
    _, _, _, y, _, _ = fixed.direct.load()
    assert np.isin(y, [0, 1]).all()
    rows = {}
    for m, d in doc["models"].items():
        base, _, _, full = np.moveaxis(streams[m], -1, 0)
        last = (base - y) ** 2
        results = {}
        for age in range(1, 5):
            r = d["limits"][str(age)]
            lo, hi = np.asarray(r["lo"]), np.asarray(r["hi"])
            assert (lo <= hi).all()
            choice = np.where(y == 1, hi, lo)
            err = (choice - y) ** 2
            assert (err <= last + 1e-12).all()
            combined = np.minimum(err, (full - y) ** 2)
            last = err
            panels = {}
            for i, k in enumerate(fixed.direct.phases.IDS):
                ref = old["panels"][k]

                def upper(loss, ref=ref, i=i):
                    return float(ref["brier"] - loss[i].mean() + 1e-12)

                extra = upper(combined)
                lower = ref["models"][m]["1"]["gain"]
                if age == 4:
                    assert extra >= lower - 1e-12
                panels[k] = {
                    "vsRemoved": float(((base[i] - y[i]) ** 2 - err[i]).mean() + 1e-12),
                    "upper": upper(err),
                    "withFull": extra,
                    "excludedWithFull": extra < 0.0005,
                    "fullWins": int((combined[i] < err[i] - 1e-12).sum()),
                }
            results[str(age)] = panels
        rows[m] = results
    return {
        "run": 1574,
        "parent": BASE,
        "forecasts": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        output = run(parser.parse_args().folder)
    b.decoder.print_report(output)
