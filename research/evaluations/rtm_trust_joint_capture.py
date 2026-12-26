"""R1318. Reuse both signed archives and acquire only the missing joint-plan checks."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_age_confirm_signed as previous
import rtm_trust_joint_sites as sites
import torch

choice = sites.choice

root, b, plan, digest = choice.root, choice.b, choice.plan, choice.digest
checks = previous.checks
PATH = root / "rtm-autoresearch-1318-capture.json.gz"
LOCK = "752f92e049f71e99a8df140eb3974784665fa53b2dd61c4b0be60677cce15c6e"


def collect(folder=None, saved=None):
    assert (folder is None) != (saved is None)
    doc = b.fresh.read(sites.PATH)
    earlier = b.fresh.read(sites.original.win.signed.PATH)
    assert digest(earlier) == sites.original.win.LOCK
    assert digest(doc) == LOCK
    before = b.fresh.read(previous.RAW)
    parent = b.fresh.read(previous.pre.PATH)
    assert digest(parent) == previous.LOCK == before["choices"]
    assert (
        digest(before) == b.fresh.read(choice.condition.verified.PATH)["observations"]
    )
    entries, source = plan.more.trial.load()
    assert source == plan.more.SOURCE
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    out = [None] * 128
    counts = {"reused": 0, "openapi": 0, "mcp": 0}
    for i, v in enumerate(plan.more.trial.versions):
        entry = entries[str(v)]
        with (
            plan.more.trial.rep.active(v),
            previous.provider.witnesses()
            if folder is not None
            else nullcontext(None) as calls,
        ):
            for j, g in enumerate(np.flatnonzero(entry["matched"]).tolist()):
                idx = ((i // 8 * 4 + i % 4) * 8 + j) * 2 + (i % 8) // 4
                row = doc["entries"][idx]
                prev = earlier["entries"][idx]
                assert (
                    row["version"] == prev["version"] == v
                    and row["group"] == prev["group"] == g
                )
                scope = deepcopy(entry["data"]["groups"]["795"][g])
                src, _, _ = checks.causes.primary(weights, scope, blind=True)
                origin = scope["meta"]["source"]
                ref = parent["entries"][i * 8 + j]
                prior = before["entries"][i * 8 + j]
                assert (
                    ref["steps"] == entry["cells"][g]["steps"][:4]
                    and prior["version"] == v
                    and prior["source"] == origin
                )
                old = dict(zip(ref["steps"], prior["packets"], strict=True))
                for step, pair in zip(prev["steps"], prev["packets"], strict=True):
                    if step in old:
                        assert old[step] == pair
                    old[step] = pair
                answers = []
                packets = []
                for n, t in enumerate(row["wanted"]):
                    current = scope["rows"][t]
                    assert "confirm" not in current and t in src.visible
                    src.call = None
                    counts["reused" if t in old else origin] += 1
                    if t in old:
                        current["confirm"] = old[t]
                    elif saved is not None:
                        current["confirm"] = saved["entries"][idx]["packets"][n]
                    else:
                        path = folder / f"{idx}-{t}.json.gz"
                        if path.exists():
                            cached = b.fresh.read(path)
                            assert cached["source"] == LOCK
                            current["confirm"] = cached["packets"]
                        else:
                            with path.with_suffix(".started").open("x") as f:
                                f.write(LOCK)
                            src.call = calls[origin]
                    bit = int(checks.read(src, t, "confirm"))
                    assert bit in (0, 1) and len(current["confirm"]) == 2
                    if src.call is not None:
                        b.fresh.write(
                            path, {"source": LOCK, "packets": current["confirm"]}
                        )
                    answers.append(bit)
                    packets.append(current["confirm"])
                assert len(answers) == len(set(row["wanted"])) and out[idx] is None
                out[idx] = {
                    "version": v,
                    "group": g,
                    "steps": row["wanted"],
                    "answers": answers,
                    "packets": packets,
                }
        print(v, counts, flush=True)
    assert sum(counts.values()) == sum(len(r["wanted"]) for r in doc["entries"])
    return {"run": 1318, "choices": LOCK, "entries": out, "counts": counts}


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path)
    folder = p.parse_args().folder
    if folder:
        assert not PATH.exists()
        folder.mkdir(exist_ok=True, parents=True)
        result = collect(folder=folder)
        b.fresh.write(PATH, result)
    result = b.fresh.read(PATH)
    assert collect(saved=result) == result
    print(digest(result))
