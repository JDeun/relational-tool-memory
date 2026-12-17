"""R1324–31. Bind observations and forecasts to code before one signed trial."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_age_panel_seal as original
import rtm_trust_joint_grade as grade
import rtm_trust_joint_verify as verify
import torch

tx, trial, b, digest, repo = (
    verify.tx,
    verify.trial,
    verify.b,
    verify.digest,
    verify.repo,
)
fresh, panel, provider, sha = (
    trial.fresh,
    trial.panel,
    tx.provider,
    b.decoder.sha256_file,
)
SEAL = trial.root / "rtm-autoresearch-1324-commitment.json"


def target(v):
    return trial.root / f"rtm-autoresearch-{v}-joint-outcomes.json.gz"


def files():
    modules = (
        grade,
        grade.prior,
        tx.read.prior,
        tx.read.cap,
        tx.sites.original,
        tx.sites.plan,
        tx.sites.plan.price,
        tx.sites.plan.price.old,
        tx.checks.causes,
        trial.earlier,
        trial.previous,
    )
    paths = [p for p in original.paths() if p.suffix == ".py"]
    paths.extend(
        [
            *verify.files(),
            tx.PRED,
            Path(__file__),
            b.decoder.plan.WEIGHTS,
            panel.fixed.direct.PATH,
            panel.fixed.direct.data.PATH,
            trial.earlier.PATH,
            trial.earlier.HELD,
        ]
    )
    paths.extend(Path(mod.__file__) for mod in modules)
    return sorted({Path(p).resolve() for p in paths})


def validate(items, doc, held, old):
    ids = [x for item in items for x in panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and digest(sorted(ids)) == doc["ids"]
    assert (
        len(old) == 160000
        and old.isdisjoint(ids)
        and digest(sorted(old)) == doc["prior"]
    )
    assert (
        doc["training"] == panel.fixed.direct.SOURCE
        and doc["direct"] == panel.fixed.FROZEN
    )
    x = np.asarray([e["x"] for e in items])
    assert x.shape == (8, 32, 64, 16)
    np.testing.assert_array_equal(x.reshape(-1, 64, 16), held["held"]["x"])
    base = np.array([e["predictions"]["age_both"] for e in items])
    np.testing.assert_allclose(
        panel.forecast(x, np.zeros_like(base)), base, atol=1e-12, rtol=0
    )


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in trial.VERSIONS)
    hashes = {str(p.relative_to(repo)): sha(p) for p in files()}
    if not create:
        sealed = json.loads(SEAL.read_text())
        assert sealed["files"] == hashes
    pred = b.fresh.read(tx.PRED)
    key = pred["sites"]
    if create:
        verify.verify(key)
    items, plans = verify.inputs(key)
    validate(items, b.fresh.read(trial.PATH), b.fresh.read(trial.HELD), trial.history())
    for row, plan in zip(pred["cohorts"], plans, strict=True):
        assert row["version"] == plan["version"] and row["lock"] == digest(plan)
        assert row["channel"] == "confirm" and len(row["rows"]) == 32
    fixed, extra = grade.predictions(items, plans, pred["cohorts"])
    lock = {
        "run": 1324,
        "primary": grade.PRIMARY,
        "reference": grade.REFERENCE,
        "sites": key,
        "predictions": digest(pred),
        "files": hashes,
        "requests": 16384,
        "arms": 32,
    }
    if create:
        assert hashes == {str(p.relative_to(repo)): sha(p) for p in files()}
        with SEAL.open("x") as f:
            json.dump(lock, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == lock
    return items, fixed, extra, digest(lock)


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
                    if v >= 1328:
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
    items, _, _, expected = load()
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
            / f"rtm-joint-{v}.started"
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


def report():
    items, fixed, extra, key = load()
    outcomes = []
    records = {}
    heads = set()
    for item in items:
        v = item["version"]
        arc = b.fresh.read(target(v))
        outcomes.append(decode(v, item, arc, key))
        records[v] = sha(target(v))
        heads.add(arc["publication"])
    assert len(heads) == 1
    head = verify.publication([SEAL, *files()], heads.pop())
    y, phase = map(np.stack, zip(*outcomes, strict=True))
    counts = grade.score.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        panels[name] = grade.grade(
            items[sl],
            {k: v[sl] for k, v in fixed.items()},
            {k: v[sl] for k, v in extra.items()},
            y[sl],
            phase[sl],
            counts,
        )
    return {
        "run": 1324,
        "commitment": key,
        "publication": head,
        "targets": records,
        "primary": grade.PRIMARY,
        "reference": grade.REFERENCE,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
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
