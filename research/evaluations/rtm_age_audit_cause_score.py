"""R1557. Test reallocation of active cause mass against all earlier forecasts."""

import argparse
import json

import numpy as np
import rtm_age_audit_cause as study
import torch

prior, seal = study.prior, study.seal
grader = prior.grader


def assemble(lock):
    doc = grader.read(study.PATH, lock)
    states = prior.load(study.STATES)
    assert doc["states"] == study.STATES
    data = grader.read(study.train.channel.PATH, study.train.SOURCE)
    grader.verify(doc, data, study.combine, 1556, study.encoder(states))
    previous = grader.read(prior.experiment.PATH, prior.PARENT)
    for field in ("order", "targets", "trainingBits", "revision", "channel"):
        assert previous[field] == doc[field]
    p, y, ph, novel, t, q, pi, a, r, bits = prior.forecasts(states["held"])
    p["activeGate"] = p.pop("internal")
    for k, v in doc["predictions"].items():
        name = "internal" if k == "internal" else "cause_" + k
        p[name] = prior.score.orient(np.asarray(v), bits)
    off = prior.score.orient(np.asarray(doc["off"]), bits)
    np.testing.assert_allclose(off, p["off"], atol=1e-12, rtol=0)
    p["causeOff"] = off
    assert len(p) == 45
    return p, y, ph, novel, t, q, pi, a, r, bits, states["held"]


def run(lock):
    p, y, ph, novel, t, q, pi, a, r, _, _ = assemble(lock)
    off = p["causeOff"]
    results = prior.grade(p, y, ph, novel, t, q, pi)
    old = json.loads((seal.root / "rtm-autoresearch-1555-states.json").read_bytes())
    assert old["states"] == study.STATES and old["parent"] == prior.PARENT
    live = np.arange(64)[None, :] >= t[:, None]
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        panel = results[name]
        for k, v in old["panels"][name]["brier"].items():
            assert panel["brier"]["activeGate" if k == "internal" else k] == v
        panel["recovery"] = prior.breakdown(
            a[sl, :, 0],
            r[sl, :, 0],
            live[sl],
            ph[sl],
            {"off": off[sl], "ungated": p["internal"][sl]},
            y[sl],
        )
        diff = (off[sl] - y[sl, ..., None]) ** 2 - (
            p["internal"][sl] - y[sl, ..., None]
        ) ** 2
        masks = {k: ph[sl] == i for i, k in enumerate(prior.score.old.NAMES) if i}
        masks["stable"] = np.broadcast_to(
            (np.arange(64) % 16 >= 8)[:, None], ph[sl].shape
        )
        masks["novel"] = np.broadcast_to(novel[sl, None], ph[sl].shape)
        panel["vsCauseOff"] = {
            k: [
                float(diff[..., 0][m].mean()),
                float(prior.score.average(diff)[m].mean()),
            ]
            for k, m in masks.items()
        }
        panel["pass"] = panel["pass"] and all(
            min(v) >= 0 for v in panel["vsCauseOff"].values()
        )
    return {
        "run": 1557,
        "forecasts": lock,
        "states": study.STATES,
        "parent": prior.PARENT,
        "newTargets": 0,
        "panels": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
