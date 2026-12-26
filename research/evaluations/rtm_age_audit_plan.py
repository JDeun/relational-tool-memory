"""R1085–92. Freeze one online audit position per eligible fresh observation history."""

import argparse
from pathlib import Path
from unittest.mock import patch

import rtm_age_audit_fresh as fresh
import rtm_age_confirm_transfer as frozen
import rtm_age_panel as panel
import torch

b, root, digest = panel.b, panel.root, panel.digest
VERSIONS = fresh.VERSIONS
PLAN = root / "rtm-autoresearch-1085-observations.json.gz"
stop = frozen.prev.signed.pre.early.stop


def history():
    old = panel.history()
    pending = b.fresh.read(panel.PATH)
    ids = [
        s for v in panel.VERSIONS for s in panel.attempts(pending["entries"][str(v)])
    ]
    assert len(set(ids)) == len(ids) == 16384 and old.isdisjoint(ids)
    assert (
        digest(sorted(ids)) == pending["ids"]
        and digest(sorted(old)) == pending["prior"]
    )
    return old.union(ids)


def cases(weights, entry, h):
    v = entry["version"]
    with fresh.active(v):
        select = panel.source.plan.select
        gen = select.initial_states(weights, entry, VERSIONS.index(v), [True] * 32, 2)
        for j, (initial, rows, ledger) in enumerate(gen):
            if not entry["matched"][j]:
                continue
            state = select.state(initial)
            assert state.error == 0.01 and len(ledger) == 8 and len(rows) == 64
            first = (state.fixed + state.waiting).numpy()
            prior = state.entry.sum(0)[0].numpy()
            obs = [(o.numpy(), a.numpy(), point, bit) for o, a, point, bit in rows]
            yield j, (first, prior, obs, ledger, h[3:])


def choice(j, args):
    rows, ledger = args[2:4]
    times = sorted(ledger)[:4]
    mismatch = [rows[t][3] != ledger[t] for t in times]
    index = stop(mismatch)
    assert stop(mismatch[: index + 1]) == index
    t = times[index]
    return {
        "group": j,
        "index": index,
        "step": t,
        "degraded": int(ledger[t]),
        "inspection": int(rows[t][3]),
    }


def build(weights, data, h, v):
    with patch.object(panel, "fresh", fresh), patch.object(panel, "VERSIONS", VERSIONS):
        item = panel.prepare(v, data, weights, h)
    choices = [choice(j, args) for j, args in cases(weights, item, h)]
    assert len(choices) == 16
    return {k: item[k] for k in ("version", "matched", "data", "predictions")} | {
        "choices": choices
    }


def gather(folder):
    old = history()
    entries = [b.fresh.read(folder / f"r{v}-plan.json.gz") for v in VERSIONS]
    assert [e["version"] for e in entries] == list(VERSIONS)
    ids = [s for e in entries for s in panel.attempts(e)]
    assert len(set(ids)) == len(ids) == 16384 and old.isdisjoint(ids)
    return {
        "run": 1085,
        "entries": entries,
        "prior": digest(sorted(old)),
        "ids": digest(sorted(ids)),
        "timing": panel.fixed.FROZEN,
        "direct": frozen.comparison.LOCK,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cohort", type=int, choices=VERSIONS)
    args = parser.parse_args()
    v = args.cohort
    if v:
        path = args.folder / f"r{v}-plan.json.gz"
        assert not path.exists()
        weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
        h, _ = panel.source.learn()
        data = b.fresh.read(args.folder / f"r{v}-unlabelled.json.gz")
        result = build(weights, data, h, v)
    else:
        path = PLAN
        assert not path.exists()
        result = gather(args.folder)
    b.fresh.write(path, result)
    print(path, digest(result), flush=True)
