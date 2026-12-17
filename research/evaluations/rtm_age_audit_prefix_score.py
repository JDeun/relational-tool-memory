"""R1562. Does early inference help before the receipt or affect later training?"""

import argparse
import json

import numpy as np
import rtm_age_audit_prefix as study
import rtm_age_audit_privileged as diag
import torch

ev, seal = diag.ev, study.seal
prior, grader = ev.prior, ev.grader


def split(p, y, pre, draws):
    actual = p["internal"]

    def paired(key, mask):
        delta = (p[key] - y[..., None]) ** 2 - (actual - y[..., None]) ** 2
        return {
            "clean": prior.score.paired(delta[..., 0], draws, mask),
            "uniform": prior.score.paired(prior.score.average(delta), draws, mask),
        }

    return {
        key: {
            mode: paired(key, mask) for mode, mask in (("before", pre), ("after", ~pre))
        }
        for key in ("delayed", "prefixOff", "lateOnly", "prefix_conditional")
    }


def assemble(lock):
    doc = grader.read(study.PATH, lock)
    states = prior.load(study.cause.STATES)
    assert doc["states"] == study.cause.STATES
    data = grader.read(study.train.channel.PATH, study.train.SOURCE)
    grader.verify(doc, data, study.cause.combine, 1561, study.encoder(states))
    old = grader.read(study.cause.PATH, diag.LOCK)
    for field in ("order", "targets", "trainingBits", "revision", "channel"):
        assert old[field] == doc[field]
    p, y, ph, novel, t, q, pi, _, _, bits, _ = ev.assemble(diag.LOCK)
    pre = np.arange(64)[None, :] < t[:, None]
    p["delayed"] = p.pop("internal")
    for k, v in doc["predictions"].items():
        name = "internal" if k == "internal" else "prefix_" + k
        x = np.asarray(v)
        np.testing.assert_allclose(x[:, :, 0][pre], x[:, :, 1][pre], atol=1e-10, rtol=0)
        p[name] = prior.score.orient(x, bits)
    off = prior.score.orient(np.asarray(doc["off"]), bits)
    np.testing.assert_allclose(off, p["causeOff"], atol=1e-12, rtol=0)
    p["prefixOff"] = off
    p["lateOnly"] = np.where(pre[..., None], off, p["internal"])
    assert len(p) == 57
    return p, y, ph, novel, t, q, pi, bits


def run(lock):
    p, y, ph, novel, t, q, pi, _ = assemble(lock)
    pre = np.arange(64)[None, :] < t[:, None]
    off = p["prefixOff"]
    results = prior.grade(p, y, ph, novel, t, q, pi)
    ref = json.loads((seal.root / "rtm-autoresearch-1557-cause.json").read_bytes())
    assert ref["forecasts"] == diag.LOCK
    draws = prior.score.old.draws()
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        panel = results[name]
        for k, v in ref["panels"][name]["brier"].items():
            assert panel["brier"]["delayed" if k == "internal" else k] == v
        sub = {k: v[sl] for k, v in p.items()}
        panel["split"] = split(sub, y[sl], pre[sl], draws)
        masks = {k: ph[sl] == i for i, k in enumerate(prior.score.old.NAMES) if i}
        masks["stable"] = np.broadcast_to(
            (np.arange(64) % 16 >= 8)[:, None], ph[sl].shape
        )
        masks["novel"] = np.broadcast_to(novel[sl, None], ph[sl].shape)
        extra = grader.additional(
            sub | {"off": off[sl]}, y[sl], q[sl], pi[sl], t[sl], draws, masks
        )
        panel["vsPrefixOff"] = extra["phasesVsOff"]
        panel["pass"] = panel["pass"] and extra["additionalPass"]
    return {
        "run": 1562,
        "newTargets": 0,
        "parent": diag.LOCK,
        "forecasts": lock,
        "panels": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
