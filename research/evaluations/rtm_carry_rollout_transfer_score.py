"""R1639. Evaluate only the sealed three-model transfer on the R1635 tool path."""

import sys

import numpy as np
import rtm_carry_fault_score as prior
import rtm_carry_rollout_seal as seal
import torch

OLD = "3603cbe28170aee440a710cbf78fcea1eb4ca91227aa8c4eae4d2bea5b18fa99"
source = seal.source
models = tuple(seal.runtime.FROZEN)
modes = ("both", "cause", "outcome")


def unpack(payload, readers):
    names = {r + "_" + mode for r in readers for mode in modes}
    assert set(payload) == names
    preds = {k: np.asarray(v, dtype=float) for k, v in payload.items()}
    for p in preds.values():
        assert p.shape == (3, 128, 64) and 0 <= p.min() <= p.max() <= 1
    return preds


def read(lock):
    doc = seal.b.fresh.read(seal.PATH)
    assert seal.trial.digest(doc) == lock
    assert doc == seal.prepare(source.root)
    assert set(doc["models"]) == set(models)
    internal = unpack(doc["predictions"], models)
    control = seal.b.fresh.read(source.DIRECT)
    assert seal.trial.digest(control) == doc["direct"] == seal.CONTROL
    predictions = dict(control["predictions"])
    off = np.asarray(predictions.pop("removed"))
    methods = unpack(predictions, ("linear", "bilinear"))
    paths, hit = source.score.load()
    np.testing.assert_allclose(off, paths[1, 4], rtol=0, atol=1e-12)
    for p in (*internal.values(), *methods.values()):
        np.testing.assert_allclose(p[..., 0], off[..., 0], atol=1e-10, rtol=0)
    rollouts = {
        "rollout_" + tag + "_" + k: v
        for tag, group in zip(("one", "five"), paths, strict=True)
        for k, v in zip(source.score.trial.MODES, group, strict=True)
    }
    return doc, internal, methods, off, rollouts, hit


def report(lock):
    doc, internal, methods, off, paths, hit = read(lock)
    previous = prior.reference("1630-identify", OLD)
    _, x, t, y, phase, novel = prior.direct.load()
    draws = prior.paired.draws()
    subsets = prior.subsets(phase, t) | {
        "check": hit,
        "other": ~hit,
        "novel": np.broadcast_to(novel[..., None], y.shape),
    }
    rows = {}
    for m in models:
        primary = internal[m + "_cause"]
        refs = {
            "removed": off,
            "both": internal[m + "_both"],
            "outcome": internal[m + "_outcome"],
        } | methods
        controls = prior.controls(previous[m], "r1630", 441)
        for name, p in (paths | refs).items():
            if name == "removed":  # already included as rollout_five_tool
                continue
            k = "transfer_" + name
            assert k not in controls
            controls[k] = ((p - y) ** 2).mean((1, 2))
        assert len(controls) == 460
        row = prior.evaluate(primary, controls, off, x, t, y, phase, novel)
        paired = prior.stats(primary, refs, y, subsets, draws)
        for r in paired.values():
            np.testing.assert_allclose(
                r["all"]["mean"],
                (r["check"]["mean"] + 7 * r["other"]["mean"]) / 8,
                rtol=0,
                atol=1e-12,
            )
        rows[m] = row | {"paired": paired}
    return {
        "run": 1639,
        "source": lock,
        "models": rows,
        "proofs": doc["models"],
        "earlier": OLD,
        "direct": seal.CONTROL,
        "development": True,
        "heldTargets": y.size,
        "newTargets": 0,
        "predictionMet": all(
            rows[m]["paired"]["removed"]["other"]["mean"] > 0
            for m in ("olmo-1b", "qwen-2b")
        ),
        "pass": all(v["pass"] for v in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
