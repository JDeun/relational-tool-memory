"""R1567. Compare training-only cause supervision with the full R1562 panel."""

import argparse
import json

import numpy as np
import rtm_age_audit_teacher as teacher
import torch

base = teacher.prior
sc, trial, seal = base.sc, base.trial, base.seal
score = sc.prior.score


def assemble(lock):
    doc = sc.grader.read(teacher.PATH, lock)
    states = sc.prior.load(teacher.study.cause.STATES)
    assert doc["states"] == teacher.study.cause.STATES
    data = sc.grader.read(teacher.train.channel.PATH, teacher.train.SOURCE)
    sc.grader.verify(
        doc, data, teacher.study.cause.combine, 1566, teacher.study.encoder(states)
    )
    old = sc.grader.read(teacher.study.PATH, trial.EARLY)
    for k in ("trainingBits", "order", "channel", "revision"):
        assert doc[k] == old[k]
    targets, meta = teacher.labels(states["train"])
    assert meta == doc["supervision"] and meta["original"] == old["targets"]
    assert seal.digest(targets.tolist()) == doc["targets"]
    p, y, ph, novel, t, q, pi, bits = sc.assemble(trial.EARLY)
    pre = np.arange(64)[None, :] < t[:, None]
    p["early"] = p.pop("internal")
    for k, v in doc["predictions"].items():
        key = "internal" if k == "internal" else "teacher_" + k
        a = np.asarray(v)
        np.testing.assert_allclose(a[:, :, 0][pre], a[:, :, 1][pre], atol=1e-10, rtol=0)
        p[key] = score.orient(a, bits)
    p["teacherOff"] = score.orient(np.asarray(doc["off"]), bits)
    np.testing.assert_allclose(p["teacherOff"], p["prefixOff"], rtol=0, atol=1e-12)
    p["teacherLateOnly"] = np.where(pre[..., None], p["teacherOff"], p["internal"])
    assert len(p) == 69
    return p, y, ph, novel, t, q, pi, bits, doc, old, states["held"]


def diagnose(p, y, ph, bits, doc, old, held):
    z = torch.tensor(held["states"], dtype=torch.float64)
    prob = torch.tensor(doc["belief"]["internal"], dtype=torch.float64)
    q = prob[..., None, None]
    joint = q * z + (1 - q) * z.flip(-3)
    h = (ph == 2)[..., None]
    u, d, _ = base.reference(joint.numpy(), h)
    fault = {}
    for key, raw, model in (
        ("internal", doc, "internal"),
        ("early", old, "internal"),
        ("teacher_conditional", doc, "conditional"),
    ):
        pred, _, f = trial.recover(
            z, prob, torch.tensor(raw["signals"][model], dtype=torch.float64)
        )
        np.testing.assert_allclose(
            score.orient(pred.numpy(), bits), p[key], rtol=0, atol=1e-12
        )
        fault[key] = score.orient(f.numpy(), bits)
    return {
        k: base.split(
            p[k],
            p["internal"],
            fault[k],
            fault["internal"],
            y[..., None],
            h,
            score.orient(u, bits),
            score.orient(d, bits),
        )
        for k in ("early", "teacher_conditional")
    }


def run(lock):
    p, y, ph, novel, t, q, pi, bits, doc, old, held = assemble(lock)
    panels = sc.prior.grade(p, y, ph, novel, t, q, pi)
    detail = diagnose(p, y, ph, bits, doc, old, held)
    ref = json.loads((seal.root / "rtm-autoresearch-1562-prefix.json").read_bytes())
    assert ref["forecasts"] == trial.EARLY
    draws = score.old.draws()
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        panel = panels[name]
        for k, v in ref["panels"][name]["brier"].items():
            assert panel["brier"]["early" if k == "internal" else k] == v
        masks = {k: ph[sl] == i for i, k in enumerate(score.old.NAMES) if i}
        masks["stable"] = np.broadcast_to(
            (np.arange(64) % 16 >= 8)[:, None], ph[sl].shape
        )
        masks["novel"] = np.broadcast_to(novel[sl, None], ph[sl].shape)
        sub = {k: v[sl] for k, v in p.items()}
        extra = sc.grader.additional(
            sub | {"off": sub["teacherOff"]}, y[sl], q[sl], pi[sl], t[sl], draws, masks
        )
        panel["vsTeacherOff"] = extra["phasesVsOff"]
        panel["pass"] = panel["pass"] and extra["additionalPass"]
        active = np.isin(ph[sl], [1, 2])
        panel["active"] = {
            k: {
                m: {
                    "clean": score.paired(v[sl, ..., 0], draws, active),
                    "uniform": score.paired(score.average(v[sl]), draws, active),
                }
                for m, v in row.items()
            }
            for k, row in detail.items()
        }
    return {
        "run": 1567,
        "forecasts": lock,
        "parent": trial.EARLY,
        "newTargets": 0,
        "panels": panels,
        "pass": all(r["pass"] for r in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
