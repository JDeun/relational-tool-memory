"""R1252. Fetch only missing signed non-target confirmations on selected steps."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_age_confirm_signed as previous
import rtm_trust_confirm as choice
import torch

root, b, plan, digest = choice.root, choice.b, choice.plan, choice.digest
checks = previous.checks
PATH = root / "rtm-autoresearch-1252-confirm.json.gz"
LOCK = "476309779d95b711847fb42232aca0541c1cf80e0652ba46c0a8120fc8055df1"


def collect(folder=None, saved=None):
    assert (folder is None) != (saved is None)
    doc = b.fresh.read(choice.PATH)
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
                assert (
                    row["cohort"],
                    row["version"],
                    row["matched"],
                    row["group"],
                ) == (i, v, j, g)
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
                answers = []
                packets = []
                for n, t in enumerate(row["steps"]):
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
                assert len(answers) == 8 and out[idx] is None
                out[idx] = {
                    "version": v,
                    "group": g,
                    "steps": row["steps"],
                    "answers": answers,
                    "packets": packets,
                }
        print(v, counts, flush=True)
    assert sum(counts.values()) == 1024
    return {"run": 1252, "choices": LOCK, "entries": out, "counts": counts}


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
