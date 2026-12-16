"""R945. Acquire only missing non-target rechecks at the 32 already-inspected steps."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_twin_trial as run
import torch

paths, b, trial, twins = run.paths, run.b, run.trial, run.twins
provider = twins.provider
checks = paths.p.budget.history.ret.rel.checks
raw = run.root / "rtm-autoresearch-945-more.json.gz"


def expand(v, entry, extra=None):
    scopes = deepcopy(entry["data"]["groups"]["795"])
    assert len(scopes) == 16 and (extra is None or len(extra) == 16)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    records, steps, values = [], [], []
    with twins.active(v):
        provider.select_fixture(795)
        with provider.witnesses() if extra is None else nullcontext(None) as calls:
            for i, s in enumerate(scopes):
                source, _, _ = checks.causes.primary(weights, s, blind=True)
                eligible = sorted(source.visible)
                existing = [k for k, row in enumerate(s["rows"]) if "degraded" in row]
                missing = sorted(set(eligible) - set(existing))
                assert len(missing) == 24 and existing == entry["cells"][i]["steps"]
                if calls:
                    source.call = calls[s["meta"]["source"]]
                else:
                    assert set(extra[i]) == {str(k) for k in missing}
                    for k in missing:
                        s["rows"][k]["degraded"] = extra[i][str(k)]
                replies = {k: int(checks.read(source, k, "degraded")) for k in eligible}
                records.append({str(k): s["rows"][k]["degraded"] for k in missing})
                steps.append(eligible)
                values.append([replies[k] for k in eligible])
    return records, np.asarray(steps), np.asarray(values)


def collect(folder):
    doc, key = run.published()
    assert not raw.exists()
    responses = {}
    for v in twins.VERSIONS:
        path = folder / f"r945-{v}.json.gz"
        item = doc["entries"][str(v)]
        if not path.exists():
            with (folder / f"r945-{v}.started").open("x") as stream:
                stream.write(key)
            extra, _, _ = expand(v, item)
            b.fresh.write(path, {"source": key, "version": v, "records": extra})
        data = b.fresh.read(path)
        assert data["source"] == key and data["version"] == v
        responses[str(v)] = data["records"]
        print(v, trial.digest(data), flush=True)
    b.fresh.write(raw, {"source": key, "run": 945, "replies": responses})


def reach(y, phase, steps, reply, original):
    assert y.shape == phase.shape == (4, 2, 16, 64) and steps.shape == reply.shape == (
        4,
        2,
        16,
        32,
    )
    np.testing.assert_array_equal(steps[:, 0], steps[:, 1])
    assert (np.diff(steps, axis=-1) > 0).all() and steps.min() >= 0 and steps.max() < 64
    assert np.isin(reply, [0, 1]).all() and np.isin(y, [0, 1]).all()
    active = np.isin(phase[:, 0], [1, 2])
    different = y[:, 0] != y[:, 1]
    assert not (different & ~active).any()
    at = steps[:, 0]
    inspected = np.take_along_axis(active, at, axis=-1)
    changed = reply[:, 0] != reply[:, 1]
    assert not (changed & ~inspected).any()
    first = np.where(changed, at, 64).min(-1)
    start = np.where(inspected, at, 64).min(-1)
    assert (first <= original).all()
    time = np.arange(64)
    missed = different & (time < first[..., None])
    unavailable = missed & (time < start[..., None])
    unchanged = missed & ~unavailable
    old = different & (time < original[..., None])
    result = {}
    for name, sel in [("all", slice(None)), *((str(i), i) for i in range(4))]:
        count = int(different[sel].sum())
        assert count > 0
        row = {
            "different": count,
            "noInspection": int(unavailable[sel].sum()),
            "sameReply": int(unchanged[sel].sum()),
        }
        for n, mask in (("eight", old), ("thirtyTwo", missed)):
            unresolved = int(mask[sel].sum())
            row[n] = {
                "unresolved": unresolved,
                "coverage": 1 - unresolved / count,
                "lowerBound": 0.25 * unresolved / mask[sel].size,
            }
        result[name] = row
    return {
        "rows": result,
        "distinguished": int((first < 64).sum()),
        "familiesImproved": sum(
            result[str(i)]["eight"]["unresolved"]
            > result[str(i)]["thirtyTwo"]["unresolved"]
            for i in range(4)
        ),
    }


def report():
    doc, key = run.published()
    recent = b.fresh.read(raw)
    assert recent["source"] == key and recent["run"] == 945
    labels, phase, times, replies = [], [], [], []
    for v in twins.VERSIONS:
        entry = doc["entries"][str(v)]
        _, steps, values = expand(v, entry, recent["replies"][str(v)])
        for i, cell in enumerate(entry["cells"][:16]):
            idx = np.searchsorted(steps[i], cell["steps"])
            np.testing.assert_array_equal(steps[i, idx], cell["steps"])
            np.testing.assert_array_equal(
                values[i, idx], doc["audit"][str(v)][i]["replies"]
            )
        y, p, _ = run.signed.decode(
            v, entry, b.fresh.read(run.target(v)), key, twins.active
        )
        labels.append(y[:16])
        phase.append(p[:16])
        times.append(steps)
        replies.append(values)

    def paired(x):
        return np.asarray(x).reshape(2, 4, 16, -1).swapaxes(0, 1)

    result = reach(
        *map(paired, (labels, phase, times, replies)), paths.paired(doc)[:, :16, 1]
    )
    return {
        "run": 945,
        "source": key,
        "extraConfirmations": 3072,
        "newTargets": 0,
        "targetsReplayed": 8192,
        "sha256": b.decoder.sha256_file(raw),
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.folder:
        collect(args.folder)
    else:
        b.decoder.print_report(report())
