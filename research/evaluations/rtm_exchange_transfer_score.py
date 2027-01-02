"""R991. Score only after checking the published R932 ballot and signed receipts."""

import re
import subprocess
from pathlib import Path

import numpy as np
import rtm_exchange_transfer as transfer
import torch

audit, b, trial = transfer.audit, transfer.b, transfer.trial
DIGEST = "797ea244b73150d71d4516220e5b90043321e8dc00998e592393f98257111579"


def publication(head):
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    assert re.fullmatch(r"[a-f0-9]{40}", head)
    files = [transfer.PATH, Path(transfer.__file__), Path(__file__)]
    paths = [str(f.resolve().relative_to(repo)) for f in files]
    commit = git("log", "-1", "--format=%H", "--diff-filter=A", "--", paths[0])
    assert re.fullmatch(r"[a-f0-9]{40}", commit)
    git("merge-base", "--is-ancestor", commit, head)
    for name in paths:
        assert (
            git("rev-parse", commit + ":" + name)
            == git("hash-object", name)
            == git("rev-parse", head + ":" + name)
        )
    return commit


def compare(preds, y, t, novel, phase):
    assert y.shape == phase.shape == (128, 64) and t.shape == novel.shape == (128,)
    assert set(np.unique(phase)) == set(range(5)) and t.sum() == 64
    assert set(preds) == {
        "removed",
        "linear",
        "bilinear",
        "outcomeShared",
        "outcomeLinear",
        "outcomeBilinear",
        *transfer.joint.NAMES,
    }
    losses = {}
    for key, p in preds.items():
        x = np.asarray(p)
        assert x.shape == y.shape and 0 <= x.min() <= x.max() <= 1
        losses[key] = (x - y) ** 2
    loss = losses["jointBilinear"]
    d = losses["removed"] - loss
    result = audit.check.compare(d)
    unseen = float(d[novel].mean())
    by = {
        name: float(d[t[:, None] & (phase == j)].mean())
        for j, name in enumerate(audit.check.phases.NAMES)
    }
    margins = {
        k: float((v - loss).mean()) for k, v in losses.items() if k != "jointBilinear"
    }
    passed = (
        min(margins.values()) >= 0.0005
        and result["bounds"][0] > 0
        and unseen >= 0
        and by["changedRule"] >= 0.001
        and min(
            by[n] for n in ["inspectionFault", "returnedRule", "returnedInspection"]
        )
        >= -0.0005
    )
    return {
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "vsRemoved": result,
        "margins": margins,
        "novel": unseen,
        "matchedPhases": by,
        "pass": passed,
    }


def report():
    forecasts = b.fresh.read(transfer.PATH)
    assert trial.digest(forecasts) == DIGEST == trial.digest(transfer.build())
    doc, ballot, seal = audit.verified()
    assert forecasts["attempts"] == doc["attemptDigest"] == ballot["attempts"]
    ys, t, novel, phases, ids, commits = [], [], [], [], [], set()
    outcomes = {}
    for v in audit.versions:
        arc = b.fresh.read(audit.target(v))
        commits.add(publication(arc["publication"]))
        entry = doc["entries"][str(v)]
        y, phase, attempts = audit.decode(v, entry, arc, seal)
        ys.extend(y)
        phases.extend(phase)
        t.extend(entry["matched"])
        novel.extend(entry["data"]["novel"])
        ids.extend(attempts)
        outcomes[str(v)] = b.decoder.sha256_file(audit.target(v))
    assert (
        len(commits) == 1
        and len(ids) == len(set(ids)) == 8192
        and trial.digest(sorted(ids)) == forecasts["attempts"]
    )
    rows = {
        k: compare(
            v,
            np.asarray(ys),
            np.asarray(t, bool),
            np.asarray(novel, bool),
            np.asarray(phases),
        )
        for k, v in forecasts["predictions"].items()
    }
    return {
        "run": 991,
        "inputs": DIGEST,
        "commit": commits.pop(),
        "sharedWith": list(audit.versions),
        "newTargets": 0,
        "heldTargets": len(ids),
        "outcomes": outcomes,
        "seal": seal,
        "results": rows,
        "pass": rows["eight"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
