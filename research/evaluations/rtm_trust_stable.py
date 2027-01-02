"""R1223. Complete only the missing signed non-target stable training checks."""

import argparse
import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_trust_more as prior
import torch

opp, b, digest, root = prior.opp, prior.b, prior.digest, prior.root
PATH = root / "rtm-autoresearch-1223-stable.json.gz"


def separated(train, held):
    def ids(group):
        return [
            r["query"]["attempt"]
            for item in group.values()
            for rows in item["data"]["groups"].values()
            for g in rows
            for r in g["rows"]
        ]

    a, c = ids(train), ids(held)
    assert len(set(a)) == len(a) == len(set(c)) == len(c) == 16384 and set(
        a
    ).isdisjoint(c)
    return [digest(sorted(x)) for x in (a, c)]


def read_path(weights, v, item, audit, i, extra, call=None, folder=None):
    run = 795 + i // 16
    scope = deepcopy(item["data"]["groups"][str(run)][i % 16])
    assert opp.provider.fixture.run == run and item["matched"][i]
    source, _, _ = opp.checks.causes.primary(weights, scope, blind=True)
    steps = sorted(source.visible)
    original = item["cells"][i]["steps"]
    assert len(steps) == 32 and len(original) == 8
    assert [k for k, r in enumerate(scope["rows"]) if "degraded" in r] == original
    assert [int(opp.checks.read(source, t, "degraded")) for t in original] == audit[i][
        "replies"
    ]
    missing = sorted(set(steps) - set(original))
    assert len(missing) == 24
    if call is not None:
        assert run == 796 and not extra and folder is not None
        source.call = call[scope["meta"]["source"]]
    else:
        assert set(extra) == set(map(str, missing))
    cache = {}
    for t in missing:
        row = scope["rows"][t]
        if call is None:
            row["degraded"] = extra[str(t)]
        else:
            path = folder / f"{v}-{i}-{t}.json"
            if path.exists():
                row["degraded"] = json.loads(path.read_bytes())
        answer = opp.checks.read(source, t, "degraded")
        assert int(answer) in (0, 1)
        cache[str(t)] = row["degraded"]
        if call is not None and not path.exists():
            with path.open("x") as stream:
                json.dump(cache[str(t)], stream)
    replies = [int(opp.checks.read(source, t, "degraded")) for t in steps]
    return cache, {"steps": steps, "replies": replies}


def build(train, key, weights, folder=None, cache=None):
    files = b.fresh.read(opp.raw)
    assert files["source"] == key and files["run"] == 945
    out, archive = {}, {}
    for v in opp.twins.VERSIONS:
        item = train["entries"][str(v)]
        audit = train["audit"][str(v)]
        out[str(v)] = {}
        archive[str(v)] = {}
        with opp.twins.active(v):
            for fixture in (795, 796):
                opp.provider.select_fixture(fixture)
                ids = np.flatnonzero(item["matched"])[
                    8 * (fixture - 795) : 8 * (fixture - 794)
                ].tolist()
                assert len(ids) == 8
                live = fixture == 796 and cache is None
                with opp.provider.witnesses() if live else nullcontext(None) as call:
                    for i in ids:
                        if fixture == 795:
                            extra = files["replies"][str(v)][i]
                        else:
                            extra = {} if live else cache[str(v)][str(i)]
                        records, trace = read_path(
                            weights, v, item, audit, i, extra, call, folder
                        )
                        if fixture == 796:
                            out[str(v)][str(i)] = records
                            if v >= 941:
                                assert trace == archive[str(v - 4)][str(i)]
                        archive[str(v)][str(i)] = trace
        print(v, digest(archive[str(v)]), flush=True)
    assert sum(len(r) for vv in out.values() for r in vv.values()) == 1536
    return {
        "run": 1223,
        "source": key,
        "original": digest(files),
        "stable": out,
        "paths": archive,
    }


def run(folder):
    train, key = opp.run.published()
    held, valid = prior.trial.load()
    assert valid == prior.SOURCE
    ids = separated(train["entries"], held)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if folder is not None:
        assert not PATH.exists()
        folder.mkdir(exist_ok=True, parents=True)
        doc = build(train, key, weights, folder)
        b.fresh.write(PATH, doc | {"ids": ids})
    raw = b.fresh.read(PATH)
    assert raw == build(train, key, weights, cache=raw["stable"]) | {"ids": ids}
    print(digest(raw))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    run(parser.parse_args().collect)
