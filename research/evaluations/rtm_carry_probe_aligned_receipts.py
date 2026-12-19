"""R1886. Use the same online tool criterion to acquire training confirmations."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rtm_carry_probe_receipts as receipts
import rtm_carry_probe_temporal_data as data
import torch

trial, provider, b = data.trial, receipts.provider, receipts.b
PATH = data.PATH.with_name("rtm-autoresearch-1886-aligned.json.gz")


def histories():
    archive, _ = data.timing.read()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    history = trial.factors.history
    for i, v, entry, flags in history.entries(0, 4):
        h = data.timing.source.prior.hazards(np.array([archive["mixtures"][i]]))[0]
        assert v == archive["sets"][i]["version"]
        for j, (initial, rows, ledger) in enumerate(
            history.states.initial_states(weights, entry, i, flags, 2)
        ):
            run = provider.fixture.run
            assert run == history.source.replay.pilot.study.RUNS[j // 16]
            scope = entry["data"]["groups"][str(run)][j % 16]
            source = history.observed.Inspections(scope, None)
            steps = sorted(ledger)
            assert steps == [k for k, r in enumerate(scope["rows"]) if "degraded" in r]
            state = history.states.state(initial)
            args = (
                (state.fixed + state.waiting).numpy(),
                state.entry.sum(0)[0].numpy(),
                rows,
                steps,
                h,
            )
            yield v, j, run, source, args, ledger


def receive(source, args, ledger, access, saved):
    checks = []

    def read(j, slot):
        assert j == len(checks)
        t = args[3][j]
        target = source.surveys[t][2]
        current = source.requests[t][2]
        options = [p for p in range(4) if p != target]
        assert current == options[args[2][t][2] - 1]
        order = [current] + [p for p in options if p != current]
        item = None if saved is None else saved[j]
        point = order[slot]
        assert point != target
        if slot == 0:
            assert (
                receipts.verify(source, t, point, source.scope["rows"][t]["degraded"])
                == ledger[t]
            )
        calls = access() if slot and item is None else None
        result = receipts.branch(source, t, point, slot, calls, item)
        checks.append(result)
        return result["bit"]

    _, _, chosen = trial.trace(*args[:4], read, args[4], "tool", 0.05)
    assert len(checks) == 8 and chosen == [r["branch"] for r in checks]
    return checks


def run(folder=None, *, output=PATH, number=1886, reader=receive):
    old = b.fresh.read(output) if output.exists() else None
    if not old:
        if folder is None:
            raise FileNotFoundError("Pass --collect for initial local acquisition")
        folder.mkdir(parents=True, exist_ok=True)
    out = []
    for v, j, run_id, source, args, ledger in histories():
        if j % 16 == 0:
            stack = ExitStack()
            handles = []
        path = folder / f"train-{v}-{j}.json.gz" if not old else None
        cached = (
            old["rows"][len(out)]
            if old
            else b.fresh.read(path)
            if path.exists()
            else None
        )

        def access(handles=handles, stack=stack):
            if not handles:
                handles.append(stack.enter_context(provider.witnesses()))
            return handles[0]

        try:
            checks = reader(
                source,
                args,
                ledger,
                access,
                None if cached is None else cached["checks"],
            )
            row = {"version": v, "index": j, "fixture": run_id, "checks": checks}
            if cached is None:
                b.fresh.write(path, row)
                assert row == b.fresh.read(path)
            else:
                assert row == cached
            out.append(row)
        except BaseException:
            stack.close()
            raise
        if j % 16 == 15:
            stack.close()
            print(v, run_id, len(out), flush=True)
    assert len(out) == 128
    doc = {"source": data.timing.TRAIN, "run": number, "rows": out}
    if not old:
        b.fresh.write(output, doc)
    assert doc == b.fresh.read(output)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    doc = run(parser.parse_args().collect)
    print(
        b.decoder.sha256_file(PATH),
        np.bincount(
            [c["branch"] for r in doc["rows"] for c in r["checks"]], minlength=3
        ),
    )
