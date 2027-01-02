"""R1078. Collect or replay one signed confirm packet pair per eligible profile."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import rtm_age_confirm as pre
import rtm_confirmation_trial as checks
import torch

b, root, full, digest = pre.b, pre.root, pre.full, pre.digest
provider = checks.trial
RAW = root / "rtm-autoresearch-1078-signed.json.gz"
LOCK = "3824e398cd694d0dc15cd0c1db1c5394970ee5d165734da866f97f6d25d9cbc6"


def entries():
    proof = b.fresh.read(full.source.PATH)
    assert digest(proof) == full.score.SOURCE
    cases, key = full.replay.trial.load()
    assert key == proof["pairedSource"]
    for i, v in enumerate(full.replay.trial.versions):
        yield i, v, cases[str(v)], full.replay.trial.rep.active
    raw = b.fresh.read(full.replay.audit.inputs.PATH)
    assert digest(raw) == proof["mixedSource"]
    for i, v in enumerate(full.replay.audit.versions):
        yield i + 16, v, raw["entries"][str(v)], full.replay.audit.transfer.active


def collect(folder=None, saved=None, limit=20):
    assert (folder is None) != (saved is None)
    doc = b.fresh.read(pre.PATH)
    assert digest(doc) == LOCK
    if saved is not None:
        assert saved["choices"] == LOCK
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    out = []
    totals = {"openapi": 0, "mcp": 0}
    for i, v, entry, active in entries():
        if i >= limit:
            break
        count = 0
        with active(v):
            for lane, run in enumerate((795,) if i < 16 else (795, 796)):
                provider.select_fixture(run)
                scopes = entry["data"]["groups"][str(run)]
                with (
                    provider.witnesses()
                    if folder is not None
                    else nullcontext(None) as calls
                ):
                    for g, s in enumerate(scopes):
                        if not entry["matched"][16 * lane + g]:
                            continue
                        j = len(out)
                        choice = doc["entries"][j]
                        assert (choice["cohort"], choice["group"]) == (i, count)
                        scope = deepcopy(s)
                        origin = scope["meta"]["source"]
                        src, _, _ = checks.causes.primary(weights, scope, blind=True)
                        packets = []
                        replies = []
                        assert (
                            choice["steps"]
                            == [
                                ix
                                for ix, row in enumerate(scope["rows"])
                                if "degraded" in row
                            ][:4]
                        )
                        for n, t in enumerate(choice["steps"]):
                            assert (
                                checks.read(src, t, "degraded") == choice["values"][n]
                            )
                            row = scope["rows"][t]
                            assert "confirm" not in row
                            src.call = None
                            if saved is not None:
                                row["confirm"] = saved["entries"][j]["packets"][n]
                            else:
                                p = folder / f"confirm-{j}-{n}.json.gz"
                                if p.exists():
                                    old = b.fresh.read(p)
                                    assert old["key"] == LOCK
                                    row["confirm"] = old["packets"]
                                else:
                                    with p.with_suffix(".started").open("x") as f:
                                        f.write(LOCK)
                                    src.call = calls[origin]
                            bit = int(checks.read(src, t, "confirm"))
                            if src.call is not None:
                                b.fresh.write(
                                    p, {"key": LOCK, "packets": row["confirm"]}
                                )
                            assert bit in (0, 1) and len(row["confirm"]) == 2
                            packets.append(row["confirm"])
                            replies.append(bit)
                            totals[origin] += 1
                        out.append(
                            {
                                "version": v,
                                "source": origin,
                                "packets": packets,
                                "replies": replies,
                            }
                        )
                        count += 1
        assert count == (8 if i < 16 else 16)
        print(i, v, totals, flush=True)
    if limit == 20:
        assert len(out) == 192 and sum(totals.values()) == 768
    return {"run": 1078, "choices": LOCK, "profiles": totals, "entries": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--limit", type=int, choices=(1, 20), default=20)
    args = parser.parse_args()
    if args.folder:
        assert not RAW.exists()
        z = collect(args.folder, limit=args.limit)
        if args.limit == 20:
            b.fresh.write(RAW, z)
            print(digest(z))
    else:
        z = b.fresh.read(RAW)
        assert z == collect(saved=z)
        print(digest(z))
