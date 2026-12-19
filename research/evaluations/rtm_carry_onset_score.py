"""R1583. Measure incremental value over the same onset prior."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_duration_score as paired
import rtm_carry_onset as trial
import rtm_timing_score as timing
import torch

LOCK = "aa591d87b281304171355728a1b6546404b90b82ea6bde600a9039559e991a0a"
OLD = "c4c57709c19ae373e2ce34a7cae0c3ba38d7d957072fdbdb340e975bc0c49223"
b, root, direct = trial.b, trial.root, paired.direct


def report(folder):
    doc = b.fresh.read(trial.PATH)
    assert trial.review.prior.digest(doc) == LOCK and doc == trial.prepare(folder)
    path = root / "rtm-autoresearch-1581-review.json"
    assert b.decoder.sha256_file(path) == OLD
    earlier = json.loads(path.read_bytes())
    prev = b.fresh.read(trial.review.PATH)
    assert trial.review.prior.digest(prev) == trial.LOCK
    timed = {}
    for n, key in timing.LOCKS.items():
        r = b.fresh.read(timing.trial.archive(n))
        assert timing.digest(r) == key
        timed.update({f"r{n}_" + k: np.asarray(v) for k, v in r["predictions"].items()})
    _, x, t, y, phase, novel = direct.load()
    removed = x[..., 1].sum(-1)
    _, base = trial.inputs()
    weights = paired.draws()
    preds = {
        m: {k: np.asarray(v) for k, v in d["predictions"].items()}
        for m, d in doc["models"].items()
    }
    rows = {}
    for m, entry in earlier["models"].items():
        panels = [entry["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        assert len(keys) == 160
        extra = {
            k: np.array([r["brier"] + r["margins"][k] for r in panels])
            for k in sorted(keys)
        }
        extra["retro_" + m + "_review"] = np.array([r["brier"] for r in panels])
        additional = timing.select(timed, m)
        assert len(additional) == 19 and not set(additional) & extra.keys()
        for a in (m, "linear", "bilinear"):
            for key, val in preds[a].items():
                if (a, key) != (m, "review"):
                    additional["onset_" + a + "_" + key] = val
        extra.update({k: ((v - y) ** 2).mean((1, 2)) for k, v in additional.items()})
        assert len(extra) == 194
        p = preds[m]["review"]
        row = direct.compare(p, base, y, t, phase, novel, extra, original=removed)
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
            assert abs(panel["gain"] - panel["margins"]["shape_prior_timing"]) < 1e-12
        refs = {
            "retro_" + m + "_review": np.asarray(
                prev["models"][m]["predictions"]["review"]
            ),
            "shape_prior_timing": base,
            "onset_" + m + "_transfer": preds[m]["transfer"],
            "onset_linear_review": preds["linear"]["review"],
            "onset_bilinear_review": preds["bilinear"]["review"],
        }
        tests = {}
        for k, q in refs.items():
            loss = (q - y) ** 2
            np.testing.assert_allclose(loss.mean((1, 2)), extra[k], rtol=0, atol=1e-12)
            tests[k] = paired.estimate(
                loss - (p - y) ** 2, weights, np.ones_like(y, dtype=bool)
            )
        rows[m] = row | {"controls": len(extra), "paired": tests}
    return {
        "run": 1583,
        "parent": OLD,
        "forecasts": LOCK,
        "timed": {str(k): v for k, v in timing.LOCKS.items()},
        "heldTargets": y.size,
        "newTargets": 0,
        "models": rows,
        "pass": all(r["pass"] for r in rows.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(parser.parse_args().folder)
    b.decoder.print_report(result)
