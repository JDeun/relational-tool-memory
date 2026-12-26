"""R1925. Check fresh observations and collect only selected non-target confirmations."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_carry_delivery_domains as fresh
import rtm_carry_delivery_training_receipts as train
import rtm_trust_receipt_holdout as previous
import torch

provider = fresh.provider
b = previous.b
panel = previous.prev.panel
history = train.prior.trial.factors.history
digest = previous.digest
PATH = previous.OBS.with_name("rtm-autoresearch-1925-observations.json.gz")


def archive():
    prior = previous.history()
    earlier = b.fresh.read(previous.OBS)
    ids = [a for item in earlier["entries"] for a in panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and prior.isdisjoint(ids)
    assert (
        digest(sorted(ids)) == earlier["ids"]
        and digest(sorted(prior)) == earlier["prior"]
    )
    return prior.union(ids)


def training_hazard():
    timing = train.prior.data.timing
    data, _ = timing.read()
    return timing.source.prior.hazards(np.asarray([data["mixtures"][4]]))[0]


def histories(item, weights, hazard):
    v = item["version"]
    i = fresh.VERSIONS.index(v)
    with fresh.active(v):
        stream = history.states.initial_states(weights, item, i, item["matched"], 2)
        for j, (initial, rows, ledger) in enumerate(stream):
            fixture = provider.fixture.run
            assert fixture == (795 if j < 16 else 796)
            scope = item["data"]["groups"][str(fixture)][j % 16]
            state = history.states.state(initial)
            args = (
                (state.fixed + state.waiting).numpy(),
                state.entry.sum(0)[0].numpy(),
                rows,
                sorted(ledger),
                hazard,
            )
            assert len(rows) == 64 and len(ledger) == 8
            yield j, scope, args, ledger


def checked(item, weights, hazard, folder=None):
    v = item["version"]
    data = item["data"]
    with fresh.active(v):
        rebuilt = fresh.rep.base.study.collect(weights, data["groups"])
        assert (
            rebuilt["attempts"] == data["attempts"]
            and rebuilt["novel"] == data["novel"]
        )
        np.testing.assert_allclose(
            rebuilt["traces"], data["traces"], rtol=0, atol=1e-10
        )
        _, _, matched = panel.source.plan.paths.audit.assignment(
            fresh.VERSIONS.index(v), item
        )
        assert matched.reshape(2, 16).sum(1).tolist() == [8, 8]
    result = {"version": v, "matched": matched.tolist(), "data": data}
    assert len(panel.attempts(result)) == 2048
    answers = []
    with ExitStack() as stack:
        calls = {}
        for j, scope, args, ledger in histories(result, weights, hazard):
            source = history.observed.Inspections(scope, None)
            file = folder / f"r{v}-group-{j}.json.gz" if folder else None
            saved = (
                item["checks"][j]
                if "checks" in item
                else b.fresh.read(file)
                if file is not None and file.exists()
                else None
            )
            if saved is None:
                assert file is not None
            checks = []
            for t, slot in zip(args[3], train.select(args), strict=True):
                target = source.surveys[t][2]
                point = source.requests[t][2]
                choices = [k for k in range(4) if k != target]
                assert choices[args[2][t][2] - 1] == point
                order = [point] + [k for k in choices if k != point]
                if slot and saved is None and j // 16 not in calls:
                    calls[j // 16] = stack.enter_context(provider.witnesses())
                record = train.prior.receipts.branch(
                    source,
                    t,
                    order[slot],
                    slot,
                    calls.get(j // 16),
                    saved[len(checks)] if saved is not None else None,
                )
                if not slot:
                    assert record["bit"] == ledger[t]
                checks.append(record)
            if saved is None:
                b.fresh.write(file, checks)
            else:
                assert checks == saved
            answers.append(checks)
    assert len(answers) == 32
    result["checks"] = answers
    return result


def prepare(folder, version=None):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h = training_hazard()
    saved = b.fresh.read(PATH) if PATH.exists() else None
    entries = []
    for v in (version,) if version else fresh.VERSIONS:
        if saved:
            item = saved["entries"][fresh.VERSIONS.index(v)]
            assert item["version"] == v
        else:
            raw = folder / f"r{v}-unlabelled.json.gz"
            item = {"version": v, "data": b.fresh.read(raw)}
        entry = checked(item, weights, h, folder)
        entries.append(entry)
        count = sum(c["branch"] != 0 for row in entry["checks"] for c in row)
        print(v, count, digest(entry), flush=True)
    if version:
        return
    prior = archive()
    ids = [a for item in entries for a in panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and prior.isdisjoint(ids)
    doc = {
        "run": 1925,
        "entries": entries,
        "ids": digest(sorted(ids)),
        "prior": digest(sorted(prior)),
        "priorCount": len(prior),
    }
    if not saved:
        b.fresh.write(PATH, doc)
    assert digest(doc) == digest(b.fresh.read(PATH))
    print(b.decoder.sha256_file(PATH), doc["ids"], len(prior))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cohort", type=int, choices=fresh.VERSIONS)
    args = parser.parse_args()
    assert PATH.exists() or args.folder is not None
    prepare(args.folder, args.cohort)
