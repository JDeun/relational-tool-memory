"""R1347–54. Verify a blind forecast commitment before a one-shot signed test."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_joint_trial as earlier
import rtm_trust_readmit_panel as plan
import rtm_trust_readmit_score as study
import torch

fresh, panel, b, digest = plan.fresh, plan.panel, plan.b, plan.digest
provider, verify, repo, sha = fresh.provider, earlier.verify, earlier.repo, earlier.sha
SEAL = plan.root / "rtm-autoresearch-1347-commitment.json"


def target(v):
    return plan.root / f"rtm-autoresearch-{v}-readmit-outcomes.json.gz"


def files():
    paths = {p for p in earlier.files() if p.suffix in (".py", ".safetensors")}
    paths.update(
        Path(mod.__file__).resolve()
        for mod in (
            plan,
            fresh,
            study,
            study.run,
            study.old,
            plan.blind,
            plan.blind.diag,
            panel.source.plan.select.budget.history,
        )
    )
    paths.update(
        p.resolve()
        for p in (
            plan.OBS,
            plan.PRED,
            plan.source.PATH,
            plan.source.earlier.PATH,
            plan.source.earlier.HELD,
            Path(__file__),
        )
    )
    return sorted(paths)


def hashes():
    return {str(p.relative_to(repo)): sha(p) for p in files()}


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in fresh.VERSIONS)
    bound = hashes()
    if not create:
        assert json.loads(SEAL.read_text())["files"] == bound
    obs = b.fresh.read(plan.OBS)
    data = b.fresh.read(plan.PRED)
    assert digest(obs) == data["observations"] and data["primary"] == plan.run.PRIMARY
    prior = plan.history()
    items = obs["entries"]
    assert obs["ids"] == plan.validate(items, prior) and obs["prior"] == digest(
        sorted(prior)
    )
    forecasts = data["entries"]
    for v, row, pred in zip(fresh.VERSIONS, items, forecasts, strict=True):
        assert pred["version"] == v and digest(row) == pred["observations"]
        assert len(pred["predictions"]) == 13 and pred["error"] <= 1e-10
        for arr in pred["predictions"].values():
            a = np.asarray(arr)
            assert a.shape == (32, 64) and a.min() >= 0 and a.max() <= 1
        if create:
            assert plan.cohort(v, row["data"]) == pred
            print(v, digest(pred), flush=True)
    lock = {
        "run": 1347,
        "observations": digest(obs),
        "predictions": digest(data),
        "files": bound,
        "requests": 16384,
        "primary": data["primary"],
        "arms": 13,
    }
    if create:
        assert bound == hashes()
        with SEAL.open("x") as f:
            json.dump(lock, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == lock
    return items, forecasts, digest(lock)


def decode(v, item, arc, key):
    assert arc["run"] == v == item["version"] and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            part = arc["outcomes"][str(run)]
            assert len(part) == 16
            for group in item["data"]["groups"][str(run)]:
                meta = group["meta"]
                packets = part[meta["name"]]
                split, g = group["split"], group["group"]
                ids.extend(p["receipt"]["attempt"] for p in packets)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, p, key, split)
                        for row, p in zip(group["rows"], packets, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if v >= 1351:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(key):
    items, _, expected = load()
    assert key == expected
    head = verify.publication([SEAL, *files()])
    for item in items:
        v = item["version"]
        path = target(v)
        if path.exists():
            decode(v, item, b.fresh.read(path), key)
            continue
        marker = (
            Path(
                subprocess.check_output(
                    ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
                ).strip()
            )
            / f"rtm-readmit-{v}.started"
        )
        with marker.open("x") as stream:
            stream.write(head + " " + key + "\n")
        observed = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                observed[str(run)] = provider.outcomes_for(
                    item["data"]["groups"][str(run)], key
                )
        arc = {"run": v, "seal": key, "publication": head, "outcomes": observed}
        decode(v, item, arc, key)
        b.fresh.write(path, arc)
        decode(v, item, b.fresh.read(path), key)
        print(v, sha(path), flush=True)


def grade(y, phase, matched, forecasts, counts, versions):
    old = study.old
    order = old.indices(matched)
    names = forecasts[0]["predictions"].keys()
    assert len(names) == 13 and y.shape == phase.shape == (4, 32, 64)
    assert all(names == v["predictions"].keys() for v in forecasts)
    pred = {k: np.stack([v["predictions"][k] for v in forecasts]) for k in names}
    primary = plan.run.PRIMARY
    costs = {k: (p - y) ** 2 for k, p in pred.items()}
    vs = {
        k: old.compare(x - costs[primary], order, counts)
        for k, x in costs.items()
        if k != primary
    }
    assert len(vs) == 12
    known = np.where(matched[..., None], costs["force"], costs["ignore"])
    diff = costs[primary] - known
    excess = {
        "matched": float(diff[matched].mean()),
        "wrong": float(diff[~matched].mean()),
    }
    rows = []
    stats = {k: {"matched": 0, "wrong": 0} for k in plan.run.MODES}
    for i, v in enumerate(forecasts):
        for j in range(32):
            first = {k: study.first(v["events"][k][j]) for k in plan.run.MODES}
            t = first["immediate"]
            if t is None:
                assert all(x is None for x in first.values())
                continue
            for k, x in first.items():
                if x is not None:
                    assert t <= x < 64
                    stats[k]["matched" if matched[i, j] else "wrong"] += 1
            use = (costs["ignore"][i, j] - costs["force"][i, j])[t:]
            delay = (costs["immediate"][i, j] - costs[primary][i, j])[t:]
            rows.append(
                {
                    "cohort": versions[i],
                    "groupIndex": j,
                    "matched": bool(matched[i, j]),
                    "phase": int(phase[i, j, t]),
                    "index": first,
                    **{
                        label: {
                            "n": len(use[:n]),
                            "use": float(use[:n].mean()),
                            "delay": float(delay[:n].mean()),
                        }
                        for label, n in (("eight", 8), ("toEnd", 64))
                    },
                }
            )
    a, c = stats["immediate"], stats[primary]
    guard = c["wrong"] < a["wrong"] and c["matched"] >= a["matched"]
    aux = {
        k: old.compare(costs[k] - costs["posterior"], order, counts)
        for k in ("force", "ignore", "half")
    }
    ok = all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for v in vs.values()
    )
    return {
        "pass": ok and guard and max(excess.values()) <= 0.0005,
        "guard": guard,
        "excess": excess,
        "vs": vs,
        "counts": stats,
        "firstResumptions": rows,
        "brier": {k: float(x.mean()) for k, x in (costs | {"known": known}).items()},
        "posterior": aux,
        "posteriorPass": all(
            v["gain"] > 0 and v["bounds"][0] > 0 for v in aux.values()
        ),
    }


def report():
    items, forecasts, key = load()
    outcomes = []
    provenance = []
    records = {}
    heads = set()
    for i, item in enumerate(items):
        v = item["version"]
        arc = b.fresh.read(target(v))
        outcomes.append(decode(v, item, arc, key))
        with fresh.active(v):
            _, _, flags = panel.source.plan.paths.audit.assignment(i, item)
            assert flags.shape == (32,) and (flags.reshape(2, 16).sum(1) == 8).all()
            provenance.append(flags)
        records[v] = sha(target(v))
        heads.add(arc["publication"])
    assert len(heads) == 1
    head = verify.publication([SEAL, *files()], heads.pop())
    y, phase = map(np.stack, zip(*outcomes, strict=True))
    matched = np.asarray(provenance, bool)
    counts = study.old.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        panels[name] = grade(
            y[sl], phase[sl], matched[sl], forecasts[sl], counts, fresh.VERSIONS[sl]
        )
    return {
        "run": 1347,
        "commitment": key,
        "publication": head,
        "targets": records,
        "primary": plan.run.PRIMARY,
        "panels": panels,
        "newTargets": 16384,
        "pass": all(v["pass"] for v in panels.values()),
        "posteriorPass": all(v["posteriorPass"] for v in panels.values()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(allow_abbrev=False)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--create", action="store_true")
    group.add_argument("--acquire")
    args = p.parse_args()
    if args.create:
        print(load(True)[-1])
    elif args.acquire is not None:
        acquire(args.acquire)
    else:
        b.decoder.print_report(report())
