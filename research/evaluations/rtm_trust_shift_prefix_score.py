"""R1445. Publish prefix predictions before R1412 acquisition. Never issue targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_shift_prefix as run
import torch

trial, model, b = run.trial, run.model, run.b
grade, root, sha = trial.grade, trial.root, trial.sha
SEAL = root / "rtm-autoresearch-1445-commitment.json"


def files():
    return [
        *(trial.files()),
        trial.SEAL,
        run.PATH,
        Path(run.__file__),
        Path(run.plan.__file__),
        Path(__file__),
    ]


def verify(create=False):
    if create:
        assert not SEAL.exists() and not any(
            trial.target(v).exists() for v in trial.fresh.VERSIONS
        )
    hashes = {str(p.resolve().relative_to(trial.repo)): sha(p) for p in files()}
    doc = {
        "run": 1445,
        "main": run.digest(json.loads(trial.SEAL.read_text())),
        "files": hashes,
    }
    inputs, base, raw = map(b.fresh.read, (run.panel.INPUT, model.PATH, run.PATH))
    arms = run.confirm(inputs, base, raw)
    if create:
        with SEAL.open("x") as f:
            json.dump(doc, f, sort_keys=True, indent=2)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == doc
    return doc, raw, arms


def assess(y, match, stage, same, rates, sizes, arms, counts):
    tool = {k: (p - y) ** 2 for k, p in arms.items()}
    risk = {k: (p[:, None] - match) ** 2 for k, p in rates.items()}
    cost = {k: v + float(run.COST) * sizes[k][:, None] for k, v in risk.items()}

    def compare(d):
        return grade.prior.compare(grade.paired(np.broadcast_to(d, y.shape)), counts)

    vs = {
        k: compare((cost[k] - cost["stop"])[..., None])
        for k in ("blind", *[f"binary{j}" for j in range(9)])
    }
    refs = ["continuous", "softmax", "permuted", "bilinear"]
    internal = {k: compare(tool[k] - tool["attention"]) for k in refs}
    changes = tool["continuous"] - tool["attention"]
    split = {
        "same": float(changes[same].mean()),
        "reversed": float(changes[~same].mean()),
        "correct": float(changes[match].mean()),
        "wrong": float(changes[~match].mean()),
        "return1": float(changes[stage == 3].mean()),
        "return2": float(changes[stage == 4].mean()),
    }
    tools = compare(tool["binary8"] - tool["stop"])
    summary = {k: {"tool": float(v.mean())} for k, v in tool.items()}
    for k in rates:
        summary[k].update(
            link=float(risk[k].mean()),
            cost=float(cost[k].mean()),
            checks=float(sizes[k].mean()),
        )
    return {
        "summary": summary,
        "costGains": vs,
        "toolGain": tools,
        "internal": internal,
        "guard": split,
        "stopPass": bool(
            sizes["stop"].mean() < 8
            and tools["gain"] >= 0
            and all(grade.wins(row) for row in vs.values())
        ),
        "internalPass": min(split.values()) >= 0
        and all(grade.wins(row, grade.LIMIT) for row in internal.values()),
    }


def report():
    seal, raw, arms = verify()
    items, inputs, _, key = trial.load()
    assert key == seal["main"]
    rows, links, same, errors = [], [], [], []
    heads = set()
    proofs = {}
    for item, p in zip(items, inputs, strict=True):
        v = item["version"]
        arc = b.fresh.read(trial.target(v))
        heads.add(arc["publication"])
        proofs[v] = sha(trial.target(v))
        rows.append(trial.decode(item, p, arc, key))
        _, a, c = trial.layout.rates(v)
        same.append(a == c)
        with trial.fresh.active(v):
            links.append(
                list(trial.layout.assigned(v, item["data"], "target", verify=True))
            )
            flags = list(
                trial.layout.assigned(v, item["data"], "calibration", verify=True)
            )
            errors.append((np.array(p["calibration"]["logs"]) >= 0) != flags)
    assert len(heads) == 1
    head = trial.verify.publication([*files(), SEAL], heads.pop())
    y, phase = map(np.stack, zip(*rows, strict=True))
    counts = grade.prior.draws()
    panels = {}
    for name, s in grade.ERAS.items():
        q, r = [
            {k: np.asarray(v)[s] for k, v in raw[m].items()} for m in ("rates", "sizes")
        ]
        res = assess(
            y[s],
            np.asarray(links, dtype=bool)[s],
            phase[s],
            np.asarray(same)[s],
            q,
            r,
            {k: v[s] for k, v in arms.items()},
            counts,
        )
        res["calibrationError"] = float(np.asarray(errors)[s].mean())
        panels[name] = res
    return {
        "run": 1445,
        "commitment": run.digest(seal),
        "publication": head,
        "newTargets": 0,
        "reusedTargets": 16384,
        "targets": proofs,
        "panels": panels,
        **{k: all(p[k] for p in panels.values()) for k in ("internalPass", "stopPass")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--published", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.create:
        print(run.digest(verify(True)[0]))
    elif args.published:
        doc = verify()[0]
        print(trial.verify.publication([*files(), SEAL]), doc["main"])
    else:
        b.decoder.print_report(report())
