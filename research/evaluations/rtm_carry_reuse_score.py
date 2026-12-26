"""R1576. Compare adaptive retrieval to fixed outputs on the same histories."""

import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_carry_limits as prior
import rtm_carry_reuse as trial
import torch

LOCK = "26b089141209245d2b618a7fc0197efc7a401ba8f34e95f831394123c5e73792"
direct, b = prior.direct, prior.b


def starts(use):
    past = np.concatenate((np.zeros_like(use[..., :1]), use[..., :-1]), axis=-1)
    enter = use & ~past
    seen = np.maximum.accumulate(past, axis=-1)
    return {"initial": enter & ~seen, "resume": enter & seen, "continuing": use & past}


def entries(p, short, y, active):
    effect = (short - y) ** 2 - (p - y) ** 2
    assert np.all(abs(effect[~active]) < 1e-12)
    selections = starts(active)
    np.testing.assert_array_equal(np.stack(list(selections.values())).sum(0), active)
    out = {}
    for k, mask in selections.items():
        out[k] = {
            "n": int(mask.sum()),
            "mean": float(effect[mask].mean()),
            "contribution": float((effect * mask).mean()),
            "panelCounts": mask.sum((1, 2)).tolist(),
            "panelContribution": (effect * mask).mean((1, 2)).tolist(),
        }
    assert abs(sum(r["contribution"] for r in out.values()) - effect.mean()) < 1e-12
    return out


def original(model, record, streams, y):
    # Differences of mean losses recover the archived control panel exactly
    # up to rounding. Independent paired statistics still use raw predictions.
    panels = [record["models"][model]["panels"][k] for k in direct.phases.IDS]
    keys = set(panels[0]["margins"]) - {"best908"}
    assert len(keys) == 106 and all(
        keys == set(r["margins"]) - {"best908"} for r in panels
    )
    losses = {
        k: np.array([r["brier"] + r["margins"][k] for r in panels])
        for k in sorted(keys)
    }
    losses["window_" + model] = np.array([r["brier"] for r in panels])
    for i, k in enumerate(
        (
            "removed",
            "sequence_" + model + "_current",
            "window_" + model,
            "sequence_" + model + "_carry",
        )
    ):
        np.testing.assert_allclose(
            losses[k], ((streams[..., i] - y) ** 2).mean((1, 2)), rtol=0, atol=1e-12
        )
    return losses


def report(folder):
    doc = b.fresh.read(trial.PATH)
    assert trial.prior.digest(doc) == LOCK and trial.prepare(folder) == doc
    record, _, streams = prior.sources(folder)
    _, x, t, y, phase, novel = direct.load()
    off = x[..., 1].sum(-1)
    rows = {}
    events = {}
    forecasts = {}
    for m, d in doc["models"].items():
        use = np.asarray(d["logRatio"]) > trial.TOL
        assert trial.usage(use) == d["usage"]
        raw = {k: np.asarray(v) for k, v in d["predictions"].items()}
        p = raw["adaptive"]
        full = streams[m][..., 3]
        np.testing.assert_allclose(
            p, np.where(use, full, raw["short"]), rtol=0, atol=1e-12
        )
        events[m] = entries(p, raw["short"], y, use)
        assert events[m]["resume"]["n"] == np.sum(d["usage"]["resume"])
        forecasts[m] = raw
    for m in prior.prior.replay.models:
        extra = original(m, record, streams[m], y)
        controls = {
            a + "_reuse_" + k: v
            for a in (m, "linear", "bilinear")
            for k, v in forecasts[a].items()
            if (a, k) != (m, "adaptive")
        }
        assert not controls.keys() & extra.keys()
        extra.update({k: ((v - y) ** 2).mean((1, 2)) for k, v in controls.items()})
        assert len(extra) == 124
        p = forecasts[m]["adaptive"]
        row = direct.compare(p, off, y, t, phase, novel, extra)
        for panel in row["panels"].values():
            panel["best"] = min(panel["margins"], key=panel["margins"].get)
        refs = {
            "sequence_" + m + "_carry": streams[m][..., 3],
            "window_" + m: streams[m][..., 2],
            m + "_reuse_short": forecasts[m]["short"],
            "linear_reuse_adaptive": forecasts["linear"]["adaptive"],
            "bilinear_reuse_adaptive": forecasts["bilinear"]["adaptive"],
        }
        row["phaseComparisons"] = {
            k: direct.phases.gain_groups(
                (p - y) ** 2, (v - y) ** 2, t, direct.phases.phase_masks(phase)
            )
            for k, v in refs.items()
        }
        rows[m] = row | {"controls": len(extra)}
    return {
        "run": 1576,
        "parent": prior.LOCK,
        "forecasts": LOCK,
        "heldTargets": y.size,
        "newTargets": 0,
        "events": events,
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
