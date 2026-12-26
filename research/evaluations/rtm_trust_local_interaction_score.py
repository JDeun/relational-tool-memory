"""R1373. Preserve every previous blind comparator including the trained bilateral control."""

from pathlib import Path

import numpy as np
import rtm_trust_local_interaction as run
import torch

prior, fit, b = run.prior, run.fit, run.b
HEAD = "9725fdb376d7d39af14f492c582ed5d12c5d0ff8"
LOCK = "69a32b8b72abb389a66d3a4d404be0abf62ec8e97e5f229359f693484b2f17b9"


def compare(doc, old):
    flows = doc["outputs"]
    assert doc["source"] == fit.LOCK and doc["revision"] == fit.qwen.checkpoint.REVISION
    assert set(flows) == {run.PRIMARY, "rolled"}
    out = {}
    x, s = fit.make(fit.inputs()["held"])
    for k, data in flows.items():
        w = torch.tensor(data["matrix"])
        assert tuple(w.shape) == (8, 8) and w.isfinite().all() and w.norm() > 0
        assert len(data["loss"]) == 256 and np.isfinite(data["loss"]).all()
        r = torch.tensor(data["s"])
        torch.testing.assert_close(
            fit.predict(x, s, r), torch.tensor(data["pred"]), rtol=0, atol=1e-6
        )
        out[k] = np.asarray(data["pred"])
    matrix = torch.tensor(flows[run.PRIMARY]["matrix"])
    approx = fit.direct("bilinear", x, matrix)
    torch.testing.assert_close(
        approx, torch.tensor(doc["quadraticSignal"]), rtol=0, atol=1e-6
    )
    controls = doc["controls"]
    out["quadratic"] = np.asarray(controls["quadratic"])
    torch.testing.assert_close(
        fit.predict(x, s, approx),
        torch.tensor(controls["quadratic"]),
        atol=1e-6,
        rtol=0,
    )
    diff = {
        "signal": np.asarray(flows[run.PRIMARY]["s"])
        - np.array(doc["quadraticSignal"]),
        "prediction": out[run.PRIMARY] - out["quadratic"],
    }
    diagnostics = {
        k: {"max": float(abs(x).max()), "rms": float(np.sqrt((x**2).mean()))}
        for k, x in diff.items()
    }
    np.testing.assert_allclose(
        controls["restored"], out[run.PRIMARY], rtol=0, atol=1e-6
    )
    for k in ("withdrawn", "off"):
        np.testing.assert_allclose(controls[k], old[k].ravel(), rtol=0, atol=1e-6)
    checks = doc["checks"]
    assert (
        checks["shape"] == [len(fit.qwen.ORDINARY), 248320] and len(checks["hook"]) == 4
    )
    valid = (
        doc["valid"]
        and checks["ordinary"] == 0
        and max(q["error"] for q in checks["hook"]) <= 1e-5
    )
    return {k: v.reshape(8, 32, 64) for k, v in out.items()}, valid, diagnostics


def report():
    prior.trial.verify.publication(
        [
            run.PATH,
            Path(run.__file__),
            Path(fit.__file__),
            Path(fit.qwen.__file__),
            fit.data.PATH,
        ],
        HEAD,
    )
    doc = b.fresh.read(run.PATH)
    assert run.digest(doc) == LOCK
    prev, ok = prior.check(fit.inputs())
    assert ok
    outputs, valid, diagnostics = compare(doc, prev)
    refs, y, phase, matched = prior.targets()
    arms = refs | prev | outputs
    assert len(arms) == 29
    counts = prior.archive.old.draws()
    panels = {}
    for k, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        panels[k] = prior.evaluate(
            {name: p[sl] for name, p in arms.items()},
            y[sl],
            phase[sl],
            matched[sl],
            counts,
            run.PRIMARY,
        )
    return {
        "run": 1373,
        "model": LOCK,
        "publication": HEAD,
        "valid": valid,
        "approximation": diagnostics,
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": valid and all(q["pass"] for q in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    b.decoder.print_report(report())
