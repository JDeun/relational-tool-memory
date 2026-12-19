"""R1581. Score per-cause retrospective review against frozen comparators."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_duration_score as prior
import rtm_carry_review as study
import torch

LOCK = "4818474969cb35befc61797d78620fbc4b902d20dc405c436463223c3507cf4c"
OLD = "1e7839d599f2ac3c53c6a93535f9a1f1af758b6e384a24f3761ac33b16c33e41"
b, root, direct = study.b, study.root, prior.direct


def report(folder):
    doc = b.fresh.read(study.PATH)
    assert study.prior.digest(doc) == LOCK and study.prepare(folder) == doc
    path = root / "rtm-autoresearch-1579-duration.json"
    assert b.decoder.sha256_file(path) == OLD
    prev = json.loads(path.read_bytes())
    _, x, t, y, phase, novel = direct.load()
    off = x[..., 1].sum(-1)
    records = {
        m: {name: np.asarray(p) for name, p in d["predictions"].items()}
        for m, d in doc["models"].items()
    }
    signals = prior.trial.evidence()
    draws = prior.draws()
    rows = {}
    for m, original in prev["models"].items():
        panels = [original["panels"][k] for k in direct.phases.IDS]
        keys = set(panels[0]["margins"]) - {"best908"}
        assert len(keys) == 142
        extra = {
            k: np.array([panel["brier"] + panel["margins"][k] for panel in panels])
            for k in sorted(keys)
        }
        extra["duration_" + m + "_once"] = np.array([v["brier"] for v in panels])
        for a in (m, "linear", "bilinear"):
            for name, val in records[a].items():
                if (a, name) != (m, "review"):
                    extra["retro_" + a + "_" + name] = ((val - y) ** 2).mean((1, 2))
        assert len(extra) == 160
        p = records[m]["review"]
        row = direct.compare(p, off, y, t, phase, novel, extra)
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        refs = {
            "sequence_" + m + "_carry": signals[m][2],
            m + "_reuse_short": signals[m][1],
            "retro_" + m + "_recent": records[m]["recent"],
            "retro_linear_review": records["linear"]["review"],
            "retro_bilinear_review": records["bilinear"]["review"],
        }
        phases = {}
        paired = {}
        for k, q in refs.items():
            base = (q - y) ** 2
            loss = (p - y) ** 2
            np.testing.assert_allclose(base.mean((1, 2)), extra[k], atol=1e-12, rtol=0)
            phases[k] = direct.phases.gain_groups(
                loss, base, t, direct.phases.phase_masks(phase)
            )
            paired[k] = prior.estimate(base - loss, draws, np.ones_like(y, dtype=bool))
        rows[m] = row | {
            "controls": len(extra),
            "phaseComparisons": phases,
            "paired": paired,
        }
    return {
        "run": 1581,
        "forecasts": LOCK,
        "parent": OLD,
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
