"""R999. Bind causally gated verification choices to the R932 ballot before scoring."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import rtm_cause_recheck_gate as gate
import rtm_exchange_transfer_score as exchange
import torch

audit, b, trial, learn = exchange.audit, gate.b, gate.trial, gate.learn
PATH = gate.root / "rtm-autoresearch-999-commitment.json"


def prepare(doc):
    cells = audit.inputs.rows(doc["entries"])
    x = np.array([v["x"] for v in cells])
    assert x.shape == (128, 36, 3, 2, 2)
    prices = {
        k: np.asarray(v)
        for k, v in b.fresh.read(learn.LOCK)["training"]["prices"].items()
    }
    margins = learn.policy.margins(x, prices)["value"][:, learn.ACTIVE].tolist()
    held = {"x": learn.encode(x[:, learn.ACTIVE]).tolist(), "margin": margins}
    assert trial.digest(held) == doc["held"]
    m, d = learn.fit.tensors(held["x"], "cpu")
    weights = b.fresh.read(gate.root / "rtm-autoresearch-922-choices.json.gz")
    w = torch.tensor(weights["training"]["bilinear"]["matrix"], dtype=torch.float32)
    other = (learn.model.bilinear(m, d, w).sigmoid() - 0.5).numpy().reshape(128, 27)
    np.testing.assert_array_equal(
        learn.expand(x, prices, other), doc["controls"]["bilinear"]
    )
    return x, prices, margins, other


def ballot(doc, value, key):
    x, prices, margins, other = prepare(doc)
    cells = audit.inputs.rows(doc["entries"])
    models = {}
    for model in audit.models:
        proof = b.fresh.read(audit.raw(932, model))
        scores = np.array(proof["outputs"])[:, 2].reshape(128, 27)
        selected, reads = gate.choose(x, prices, margins, scores, other)
        assert selected["never"] == value["choices"]["value"]
        assert selected["always"] == value["choices"][model]
        assert selected["always"] == proof["pairs"]
        models[model] = {
            "choices": selected,
            "reads": reads,
            "predictions": {
                k: trial.digest(audit.forecast(cells, v).tolist())
                for k, v in selected.items()
            },
        }
    return {
        "run": 999,
        "source": key,
        "attempts": doc["attemptDigest"],
        "models": models,
        "code": {
            p.name: b.decoder.sha256_file(p)
            for p in (Path(__file__), Path(gate.__file__))
        },
    }


def vacant():
    assert not PATH.exists()
    for v in audit.versions:
        assert (
            not audit.target(v).exists()
            and not audit.target(v).with_suffix(".started").exists()
        )


def lock():
    vacant()
    row = ballot(*audit.verified())
    digest = trial.digest(row)
    vacant()
    with PATH.open("x") as f:
        json.dump({"commitment": digest, "ballot": row}, f, sort_keys=True, indent=2)
        f.write("\n")
    print(digest, flush=True)


def publication(head):
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    assert re.fullmatch(r"[a-f0-9]{40}", head)
    files = [PATH, Path(__file__), Path(gate.__file__)]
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
    exchange.publication(head)
    return commit


def evaluate(cells, controls, selected, y, novel, phase):
    assert set(controls) == set(audit.controls)
    assert y.shape == phase.shape == (128, 64) and novel.shape == (128,) and novel.any()
    assert selected["never"] == controls["value"]
    losses = {
        k: (audit.forecast(cells, v) - y) ** 2 for k, v in (controls | selected).items()
    }
    losses["random"] = ((np.array([v["p"] for v in cells]) - y[:, None, :]) ** 2).mean(
        1
    )
    loss = losses["whenChange"]
    d = losses["value"] - loss
    diff = audit.check.compare(d)
    margins = {
        k: float((v - loss).mean()) for k, v in losses.items() if k != "whenChange"
    }
    unseen = float(d[novel].mean())

    def phases(gain):
        return {
            name: float(gain[phase == i].mean())
            for i, name in enumerate(audit.check.phases.NAMES)
        }

    by = phases(d)
    ok = (
        min(margins.values()) >= 0.0005
        and diff["bounds"][0] > 0
        and unseen >= 0
        and by["changedRule"] >= 0.001
        and min(
            by[n] for n in ("inspectionFault", "returnedRule", "returnedInspection")
        )
        >= -0.0005
    )
    return {
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "margins": margins,
        "vsRemoved": diff,
        "novel": unseen,
        "phases": by,
        "vsAlways": phases(losses["always"] - loss),
        "pass": ok,
    }


def report():
    doc, value, key = audit.verified()
    frozen = json.loads(PATH.read_bytes())
    row = ballot(doc, value, key)
    assert frozen == {"commitment": trial.digest(row), "ballot": row}
    y, phase, ids, novel, commits = [], [], [], [], set()
    hashes = {}
    for v in audit.versions:
        arc = b.fresh.read(audit.target(v))
        commits.add(publication(arc["publication"]))
        entry = doc["entries"][str(v)]
        outcomes, phases, attempts = audit.decode(v, entry, arc, key)
        y.extend(outcomes)
        phase.extend(phases)
        ids.extend(attempts)
        novel.extend(entry["data"]["novel"])
        hashes[str(v)] = b.decoder.sha256_file(audit.target(v))
    assert (
        len(commits) == 1
        and len(ids) == len(set(ids)) == 8192
        and trial.digest(sorted(ids)) == row["attempts"]
    )
    cells = audit.inputs.rows(doc["entries"])
    models = {
        m: evaluate(
            cells,
            doc["controls"],
            v["choices"],
            np.asarray(y),
            np.asarray(novel, bool),
            np.asarray(phase),
        )
        for m, v in row["models"].items()
    }
    return {
        "run": 999,
        "commitment": frozen["commitment"],
        "source": key,
        "commit": commits.pop(),
        "models": models,
        "outcomes": hashes,
        "sharedWith": list(audit.versions),
        "heldTargets": len(ids),
        "newTargets": 0,
        "pass": all(v["pass"] for v in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        lock()
    else:
        b.decoder.print_report(report())
