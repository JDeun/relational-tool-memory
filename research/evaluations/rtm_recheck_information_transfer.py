"""R1003. Make the corrected verification decisions before acquiring any R932 outcomes."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import rtm_cause_recheck_transfer as prior
import rtm_recheck_information as task
import torch

audit, b, trial = prior.audit, prior.b, prior.trial
PATH = task.root / "rtm-autoresearch-1003-commitment.json"
FILES = [Path(m.__file__) for m in (task, task.base, prior)] + [Path(__file__)]


def ballot(doc, value, key):
    history = json.loads(prior.PATH.read_bytes())
    ref = prior.ballot(doc, value, key)
    assert history == {"commitment": trial.digest(ref), "ballot": ref}
    x, prices, margins, other = prior.prepare(doc)
    cells = audit.inputs.rows(doc["entries"])
    price = task.opportunity()
    models = {}
    for m in audit.models:
        s = np.array(b.fresh.read(audit.raw(932, m))["outputs"])[:, 2].reshape(128, 27)
        old, reads, diag = task.base.decide(x, prices, margins, s, other)
        assert old["strict"] == ref["models"][m]["choices"]["whenChange"]
        plan = task.plan(x, margins, s, other, price, old["afterChange"])
        models[m] = plan | {
            "choices": old | plan["choices"],
            "audit": diag,
            "reads": reads | plan["reads"],
            "forecasts": {
                k: trial.digest(audit.forecast(cells, v).tolist())
                for k, v in (old | plan["choices"]).items()
            },
        }
    return {
        "run": 1003,
        "source": key,
        "attempts": doc["attemptDigest"],
        "prior": history["commitment"],
        "prices": price.tolist(),
        "models": models,
        "code": {p.name: b.decoder.sha256_file(p) for p in FILES},
    }


def lock():
    def vacant():
        assert not PATH.exists()
        for v in audit.versions:
            assert (
                not audit.target(v).exists()
                and not audit.target(v).with_suffix(".started").exists()
            )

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

    assert re.fullmatch(r"[0-9a-f]{40}", head)
    prior.publication(head)
    paths = [
        str(p.resolve().relative_to(repo))
        for p in [PATH, *FILES, prior.PATH, audit.manifest]
    ]
    commit = git("log", "-1", "--format=%H", "--diff-filter=A", "--", paths[0])
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    git("merge-base", "--is-ancestor", commit, head)
    for p in paths:
        assert (
            git("rev-parse", commit + ":" + p)
            == git("hash-object", p)
            == git("rev-parse", head + ":" + p)
        )
    return commit


def evaluate(cells, controls, previous, model, y, novel, phase):
    assert set(controls) == set(audit.controls)
    assert previous["never"] == controls["value"]
    assert y.shape == phase.shape == (128, 64) and novel.shape == (128,) and novel.any()
    assert set(np.unique(phase)) == set(range(len(audit.check.phases.NAMES)))
    choices = controls | previous | model["choices"]
    losses = {
        k: (audit.forecast(cells, v) - y) ** 2
        for k, v in choices.items()
        if k not in task.DIAGNOSTIC
    }
    losses["random"] = ((np.array([v["p"] for v in cells]) - y[:, None, :]) ** 2).mean(
        1
    )
    loss = losses[task.PRIMARY]
    diff = losses["value"] - loss
    delta = audit.check.compare(diff)
    margins = {
        k: float((v - loss).mean()) for k, v in losses.items() if k != task.PRIMARY
    }
    unseen = float(diff[novel].mean())
    by = {
        name: float(diff[phase == j].mean())
        for j, name in enumerate(audit.check.phases.NAMES)
    }
    return {
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "margins": margins,
        "novel": unseen,
        "phases": by,
        "vsRemoved": delta,
        "vsAfter": audit.check.compare(losses["afterChange"] - loss),
        "changes": model["changes"],
        "audit": model["audit"],
        "robust": model["robust"],
        "pass": model["robust"]
        and min(margins.values()) >= 0.0005
        and delta["bounds"][0] > 0
        and unseen >= 0
        and task.passes(by),
    }


def report():
    doc, value, key = audit.verified()
    row = ballot(doc, value, key)
    assert json.loads(PATH.read_bytes()) == {
        "commitment": trial.digest(row),
        "ballot": row,
    }
    previous = json.loads(prior.PATH.read_bytes())["ballot"]
    assert trial.digest(previous) == row["prior"]
    ids, y, phase, novel, commits, hashes = [], [], [], [], set(), {}
    for v in audit.versions:
        arc = b.fresh.read(audit.target(v))
        commits.add(publication(arc["publication"]))
        entry = doc["entries"][str(v)]
        labels, states, attempts = audit.decode(v, entry, arc, key)
        y.extend(labels)
        phase.extend(states)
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
            previous["models"][m]["choices"],
            r,
            np.asarray(y),
            np.asarray(novel, bool),
            np.asarray(phase),
        )
        for m, r in row["models"].items()
    }
    return {
        "run": 1003,
        "source": key,
        "commitment": trial.digest(row),
        "commit": commits.pop(),
        "models": models,
        "outcomes": hashes,
        "newTargets": 0,
        "heldTargets": len(ids),
        "sharedWith": list(audit.versions),
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().lock:
        lock()
    else:
        b.decoder.print_report(report())
