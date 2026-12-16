"""R949. Two synchronized evidence filters with no cause labels in the decision."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_credit as credit
import rtm_retention_replication as rep
import rtm_twin_selection as select
import torch

b, trial, provider = rep.b, rep.trial, rep.provider
paths, run, versions = select.paths, select.run, rep.VERSIONS
archive = run.root / "rtm-autoresearch-949-forecasts.json.gz"


def forecasts(off, on, q):
    raw = np.asarray([off, on, q])
    assert np.isfinite(raw).all() and raw.min() >= -1e-12 and raw.max() <= 1 + 1e-12
    off, on, q = raw.clip(0, 1)
    x = np.array([off, on, q, on + q * (off - on), np.where(q > 0.5, off, on)])
    assert np.isfinite(x).all() and x.min() >= -1e-12 and x.max() <= 1 + 1e-12
    return x.clip(0, 1)


def lane(initial, rows, ledger):
    model = select.state(initial)
    first = [model.fixed.tolist(), model.waiting.tolist(), model.entry.tolist()]
    history = [
        [obs.tolist(), base.tolist(), int(point), None if val is None else int(val)]
        for obs, base, point, val in rows
    ]
    joint = torch.stack(
        [credit.factor(model, *row, ledger.get(t)) for t, row in enumerate(rows)]
    )
    np.testing.assert_allclose(joint.sum((1, 2)).numpy(), 1, atol=1e-12, rtol=0)
    return trial.digest([first, history]), joint.numpy()


def prepare_entry(weights, v, data):
    study = paths.audit.signed.study
    i = versions.index(v) % 4
    scopes = data["groups"]["795"]
    entry = {"data": data}
    with rep.active(v):
        g = np.arange(16)
        flags = study.check.receipts(study.probe, entry)[
            g, (g + i) % 4, (g // 4 + i) % 2
        ]
        assert flags.sum() == 8
        halves = [
            select.initial_states(weights, entry, i, [t] * 16, 1) for t in (False, True)
        ]
        cells = []
        for s, left, right in zip(scopes, *halves, strict=True):
            ledger = left[2]
            assert ledger == right[2] and len(ledger) == 8
            keys = [int(k) for k in sorted(ledger)]
            assert keys == [k for k, row in enumerate(s["rows"]) if "degraded" in row]
            sig0, off = lane(*left)
            sig1, on = lane(*right)
            x = forecasts(off[:, :, 1].sum(1), on[:, :, 1].sum(1), on[:, 1].sum(1))
            cells.append(
                {
                    "history": trial.digest([sig0, sig1, s["meta"]["source"]]),
                    "steps": keys,
                    "replies": [int(ledger[k]) for k in keys],
                    "p": x.tolist(),
                }
            )
    return entry | {"cells": cells, "matched": flags.tolist()}


def phases(v, item):
    with rep.active(v):
        rows = np.zeros((16, 64), dtype=int)
        scopes = item["data"]["groups"]["795"]
        assert len(scopes) == 16
        for j, s in enumerate(scopes):
            split, g = s["split"], s["group"]
            assert (split, g) == (provider.SPLITS[j // 8], j % 8)
            start, end, _ = provider.excursion(provider.domain(split), g)
            assert 4 <= start <= 36 and 8 <= end - start <= 20
            cause = 2 if provider.faulty_channel(split, g) else 1
            rows[j, start:end] = cause
            rows[j, end:] = cause + 2
            assert [
                provider.experiment.coordinates(r["episode"])[2] for r in s["rows"]
            ] == list(range(64))
        return rows


def validate_pair(left, r, phase):
    assert left["history"] == r["history"]
    diff = paths.divergence(left, r)
    assert np.isin(phase[diff[diff < 64]], [1, 2]).all()
    cut = int(diff.min())
    for c in (left, r):
        x = np.asarray(c["p"])
        assert x.shape == (5, 64)
        np.testing.assert_array_equal(x, forecasts(*x[:3]))
    np.testing.assert_array_equal(
        np.array(left["p"])[:, :cut], np.array(r["p"])[:, :cut]
    )


def history():
    previous = paths.history_ids()
    doc = b.fresh.read(paths.archive)
    ids = [
        x
        for e in doc["entries"].values()
        for scopes in e["data"]["groups"].values()
        for x in rep.identifiers(scopes)
    ]
    assert trial.digest(sorted(ids)) == doc["ids"]
    previous.update(ids)
    assert len(previous) == 78080
    return previous


def validate(entries):
    ids = []
    for v in versions:
        item = entries[str(v)]
        data = item["data"]
        these = rep.identifiers(data["groups"]["795"])
        assert trial.digest(these) == data["attempts"] and len(these) == 1024
        ids.extend(these)
        if (v - 949) % 8 >= 4:
            continue
        other = entries[str(v + 4)]
        assert item["matched"] == other["matched"] and sum(item["matched"]) == 8
        assert data["novel"] == other["data"]["novel"]
        phase = phases(v, item)
        np.testing.assert_array_equal(
            phases(v + 4, other), np.array([0, 2, 1, 4, 3])[phase]
        )
        for left, r, t in zip(item["cells"], other["cells"], phase, strict=True):
            validate_pair(left, r, t)
    assert len(set(ids)) == len(ids) == 16384
    return ids


def prepare(folder):
    assert not archive.exists()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    entries = {}
    for v in versions:
        data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        entries[str(v)] = prepare_entry(weights, v, data)
        print(v, "filtered", flush=True)
    ids = validate(entries)
    assert history().isdisjoint(ids)
    doc = {"entries": entries, "ids": trial.digest(sorted(ids))}
    b.fresh.write(archive, doc)
    print(trial.digest(doc), doc["ids"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    prepare(parser.parse_args().folder)
