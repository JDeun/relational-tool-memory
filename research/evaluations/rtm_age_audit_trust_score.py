"""R1548. Trust correction against direct evidence and simultaneous delivery faults."""

import argparse
import json

import numpy as np
import rtm_age_audit_trust as train
import torch

seal, w, score = train.seal, train.w, train.score
read = score.stress.study.read
ORIGINAL = "2d3628cddf05a5b3667be39b50d8f4f2c10e07c2f6f6bf157d8c9433ce8e06b4"


def verify(doc, data, mixer=train.combine, run_id=1547, transform=None):
    assert doc["run"] == run_id and doc["channel"] == train.SOURCE
    assert doc["revision"] == w.local.qwen.checkpoint.REVISION and doc["ordinary"] == 0
    assert doc["model"] == w.local.qwen.checkpoint.MODEL
    assert len(doc["checks"]) == (16 if run_id in (1561, 1566) else 8)
    for k, error in doc["checks"].items():
        assert 0 <= error <= (1e-5 if k.endswith("_full") else 1e-6)
    assert set(doc["weights"]) == set(w.TRAIN)
    for v in doc["weights"].values():
        trace = np.asarray(v["trace"])
        assert trace.shape == (384, 3) and np.isfinite(trace).all()
        assert (trace[:, 1:].max(0) > 0).all() and np.shape(v["matrix"]) == (8, 8)
    assert (
        doc["signals"].keys()
        == doc["predictions"].keys()
        == doc["belief"].keys()
        == set(w.TRAIN + w.ABLATE)
    )
    held = train.encode(data["held"])
    if transform is not None:
        held = transform(held, "held", data["held"])
    pre = np.arange(64)[None, :] < np.asarray(data["held"]["steps"])[:, None]
    for k, signal in doc["signals"].items():
        s = torch.tensor(signal, dtype=torch.float64)
        assert s.shape == (16384,) and s.isfinite().all()
        train.check_prefix(s, torch.as_tensor(pre), run_id in (1561, 1566))
        p, q = mixer(*held[2:], s)
        assert p.min() >= 0 and p.max() <= 1 and q.min() >= 0 and q.max() <= 1
        np.testing.assert_allclose(p, doc["predictions"][k], atol=1e-12, rtol=0)
        np.testing.assert_allclose(q, doc["belief"][k], atol=1e-12, rtol=0)
        if k in w.DIRECT:
            mat = torch.tensor(doc["weights"][k]["matrix"])
            _, _, replay = train.prediction(None, held, None, mat, k, mixer)
            torch.testing.assert_close(s, replay.double(), rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        doc["off"], data["held"]["predictions"]["revised"], rtol=0, atol=1e-6
    )


def assemble(lock, experiment=None):
    doc = read(experiment.PATH if experiment else train.PATH, lock)
    data, base, bits, y, phase, novel = score.load(train.SOURCE)
    if experiment:
        verify(doc, data, experiment.combine, 1552)
    else:
        verify(doc, data)
    steps = np.asarray(data["held"]["steps"])
    clean = read(w.PATH, ORIGINAL)
    bad = read(score.stress.audit.PATH, score.CORRUPT)
    assert clean["targetDigest"] == doc["targets"] and bad["parent"] == ORIGINAL
    items = seal.b.fresh.read(seal.plan.PLAN)["entries"]
    valid = np.array([e["matched"] for e in items], bool)
    extra = {
        "previous_" + k: np.stack(
            [
                np.asarray(clean["predictions"][k])[valid],
                np.asarray(bad["predictions"][k]),
            ],
            axis=-1,
        )
        for k in ("internal", *w.DIRECT)
    }
    current = {
        k: score.orient(np.array(v), bits) for k, v in doc["predictions"].items()
    }
    off = score.orient(np.asarray(doc["off"]), bits)
    forecasts = base | current | extra | {"off": off}
    assert len(forecasts) == 26
    if experiment:
        parent = read(train.PATH, experiment.PARENT)
        verify(parent, data)
        for key in ("order", "targets", "trainingBits", "revision", "channel"):
            assert doc[key] == parent[key]
        forecasts.update(
            {
                "trust_" + k: score.orient(np.asarray(parent["predictions"][k]), bits)
                for k in ("internal", *w.DIRECT)
            }
        )
        assert len(forecasts) == 31
    q = score.orient(np.array(doc["belief"]["internal"]), bits)
    pi = score.orient(train.channel.reliability(np.asarray(data["held"]["pi"])), bits)
    if experiment:
        np.testing.assert_allclose(q, pi, atol=1e-14, rtol=0)
        # Same fixed formula in torch and numpy. Use identical rounding for paired losses.
        q = pi
    return forecasts, y, phase, novel, steps, q, pi


def additional(p, y, q, pi, t, draws, masks):
    def costs(v):
        return score.average((v - [1.0, 0.0]) ** 2)

    live = np.arange(64)[None, :] >= t[:, None]
    reliability = score.paired(costs(pi) - costs(q), draws, live)
    delta = (p["off"] - y[..., None]) ** 2 - (p["internal"] - y[..., None]) ** 2
    phase = {
        k: {
            "clean": float(delta[..., 0][mask].mean()),
            "uniform": float(score.average(delta)[mask].mean()),
        }
        for k, mask in masks.items()
    }
    ok = reliability["gain"] >= 0 and all(
        min(rec.values()) >= 0 for rec in phase.values()
    )
    return {
        "beliefVsOff": reliability,
        "phasesVsOff": phase,
        "correct": score.transition(q[..., 0], t),
        "corrupt": score.transition(q[..., 1], t),
        "additionalPass": bool(ok),
    }


def run(lock, experiment=None):
    forecasts, y, ph, novel, steps, q, pi = assemble(lock, experiment)
    draws = score.old.draws()
    results = {}
    old = json.loads((seal.root / "rtm-autoresearch-1546-channel.json").read_bytes())
    assert old["forecasts"] == train.SOURCE
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        p = {k: v[sl] for k, v in forecasts.items()}
        z = score.evaluate(p, y[sl], ph[sl], novel[sl], draws, primary="internal")
        assert len(z["vs"]) == (30 if experiment else 25)
        for k, vals in old["panels"][name]["brier"].items():
            assert z["brier"][k] == vals
        masks = {k: ph[sl] == i for i, k in enumerate(score.old.NAMES) if i}
        masks["stable"] = np.broadcast_to(
            (np.arange(64) % 16 >= 8)[:, None], ph[sl].shape
        )
        masks["novel"] = np.broadcast_to(novel[sl, None], ph[sl].shape)
        z.update(additional(p, y[sl], q[sl], pi[sl], steps[sl], draws, masks))
        z["pass"] = z["pass"] and z["additionalPass"]
        results[name] = z
    return {
        "run": 1553 if experiment else 1548,
        "newTargets": 0,
        "forecasts": lock,
        "channel": train.SOURCE,
        "panels": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
