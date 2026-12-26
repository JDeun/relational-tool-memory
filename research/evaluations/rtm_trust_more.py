"""R1205. Fill gaps in recorded non-target checks on matched development paths."""

import argparse
import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_age_forecast as old
import rtm_twin_opportunities as opp
import torch

trial, b, digest, root = old.trial, old.b, old.digest, old.root
PATH = root / "rtm-autoresearch-1205-checks.json.gz"
SOURCE = "d18a4a307ac9d170bf52e26c5130e094b5bdd7e7e758e8b89cc7649ccad51fc0"


def expand(v, entry, weights, folder=None, cache=None):
    groups = deepcopy(entry["data"]["groups"]["795"])
    ids = np.flatnonzero(entry["matched"]).tolist()
    assert len(groups) == 16 and len(ids) == 8
    records = {}
    with (
        trial.rep.active(v),
        opp.provider.witnesses() if cache is None else nullcontext(None) as calls,
    ):
        for i in ids:
            scope = groups[i]
            cell = entry["cells"][i]
            src, _, _ = opp.checks.causes.primary(weights, scope, blind=True)
            original = [k for k, row in enumerate(scope["rows"]) if "degraded" in row]
            steps = sorted(src.visible)
            missing = sorted(set(steps) - set(original))
            assert len(steps) == 32 and len(missing) == 24 and original == cell["steps"]
            assert [int(opp.checks.read(src, k, "degraded")) for k in original] == cell[
                "replies"
            ]
            src.call = None if calls is None else calls[scope["meta"]["source"]]
            replies = {}
            for k in missing:
                row = scope["rows"][k]
                if cache is not None:
                    row["degraded"] = cache[str(i)][str(k)]
                else:
                    dest = folder / f"{v}-{i}-{k}.json"
                    if dest.exists():
                        row["degraded"] = json.loads(dest.read_bytes())
                value = int(opp.checks.read(src, k, "degraded"))
                assert value in (0, 1)
                replies[str(k)] = row["degraded"]
                if cache is None and not dest.exists():
                    with dest.open("x") as stream:
                        json.dump(row["degraded"], stream)
            records[str(i)] = replies
    assert cache is None or records == cache
    return records


def run(folder):
    entries, key = trial.load()
    assert key == SOURCE
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if folder is not None:
        assert not PATH.exists()
        folder.mkdir(parents=True, exist_ok=True)
        records = {}
        for v in trial.versions:
            records[str(v)] = expand(v, entries[str(v)], weights, folder)
            print(v, digest(records[str(v)]), flush=True)
        assert sum(len(r) for vv in records.values() for r in vv.values()) == 3072
        b.fresh.write(PATH, {"run": 1205, "source": key, "records": records})
    doc = b.fresh.read(PATH)
    assert doc["run"] == 1205 and doc["source"] == SOURCE
    for v in trial.versions:
        expand(v, entries[str(v)], weights, cache=doc["records"][str(v)])
    print(digest(doc), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    run(parser.parse_args().collect)
