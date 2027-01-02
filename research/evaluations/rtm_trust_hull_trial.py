"""R1289–90. Check both commitments before one target collection, then reuse it."""

import argparse
import subprocess
from unittest.mock import patch

import numpy as np
import rtm_trust_hull_transfer as aux
import rtm_trust_panel_trial as trial
import torch

seal, b = trial.seal, trial.b


def verify_publication(head):
    assert len(head) == 40 and all(c in "0123456789abcdef" for c in head)
    for p in [*aux.paths(), aux.BOUND, seal.SEAL, *seal.paths()]:
        rel = str(p.resolve().relative_to(trial.repo))
        assert subprocess.check_output(
            ["git", "rev-parse", f"{head}:{rel}"], cwd=trial.repo
        ) == subprocess.check_output(["git", "hash-object", rel], cwd=trial.repo)


def acquire(primary, key):
    doc, _ = aux.verify()
    assert doc["primary"] == primary and aux.digest(doc) == key
    original = trial.publication

    def combined():
        head = original()
        verify_publication(head)
        return head

    with patch.object(trial, "publication", combined):
        trial.acquire(primary)


def summary(doc, valid, y):
    assert (
        valid.shape == (8, 32) and y.shape == (8, 32, 64) and np.isin(y, [0, 1]).all()
    )
    assert (valid.sum(1) == 16).all()
    panels = {}
    for i, (name, sl) in enumerate((("usual", slice(4)), ("shifted", slice(4, None)))):
        p = {}
        for m, rows in doc["outputs"].items():
            p[m] = {}
            for k, r in rows.items():
                z = np.array(r["limits"])
                val = np.where(y == 0, z[0], z[1])[sl][valid[sl]].reshape(4, 2, 8, 64)
                limit = float(val.mean())
                assert 0 <= limit <= r["upper"][i] + 1e-12
                p[m][k] = {
                    "n": val.size,
                    "upper": limit,
                    "anyLabels": r["upper"][i],
                    "families": val.mean(axis=(1, 2, 3)).tolist(),
                    "explainedAll": r["explained"],
                    "valid": r["valid"],
                    "excluded": r["valid"] and limit + 1e-12 < 0.0005,
                }
        panels[name] = p
    return {
        "panels": panels,
        "allBilinearExcluded": all(
            p[m]["bilinear"]["excluded"] for p in panels.values() for m in seal.MODELS
        ),
    }


def report():
    doc, items = aux.verify()
    records = {}
    y = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        arc = b.fresh.read(path)
        records[str(v)] = {"publication": arc["publication"], "sha256": seal.sha(path)}
        y.append(trial.decode(v, e, arc, doc["primary"])[0])
    for head in {r["publication"] for r in records.values()}:
        verify_publication(head)
    valid = np.array([e["matched"] for e in items], bool)
    return {
        "run": 1290,
        "primary": doc["primary"],
        "auxiliary": aux.digest(doc),
        "outcomes": records,
        "sharedTargets": 16384,
        "extraTargets": 0,
        **summary(doc, valid, np.stack(y)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", nargs=2, metavar=("PRIMARY", "AUXILIARY"))
    args = parser.parse_args()
    if args.acquire:
        acquire(*args.acquire)
    else:
        b.decoder.print_report(report())
