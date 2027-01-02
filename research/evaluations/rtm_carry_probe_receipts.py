"""R1632. Isolated counterfactual non-target branches on signed parser fixtures."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import rtm_carry_alternative_score as price
import torch

study = price.trial
history = study.factors.history
audit = history.audit
b, provider = study.b, audit.provider
PATH = study.PATH.with_name("rtm-autoresearch-1632-receipts.json.gz")


def verify(source, t, point, packets):
    instance, _, _ = source.requests[t]
    gate, route, target, _ = source.surveys[t]
    assert 0 <= point < 4 and point != target
    meta = source.meta
    episode = source.scope["rows"][t]["episode"]
    nonce = provider.digest(
        [
            provider.domain(source.scope["split"]),
            meta["name"],
            episode,
            "recheck",
            "degraded",
        ]
    )
    g, r, states = provider.verified_pair(
        packets, meta, instance, nonce, provider.fixture.after, target
    )
    assert (
        (g, r) == (gate, route)
        and states[1 - route] == (0, 0)
        and states[route][0] == 1 << point
    )
    value = states[route][1] >> point
    assert value in (0, 1)
    return value


def acquire(source, t, point, calls):
    _, route, target, _ = source.surveys[t]
    assert 0 <= point < 4 and point != target and point != source.requests[t][2]
    meta = source.meta
    episode = source.scope["rows"][t]["episode"]
    nonce = provider.digest(
        [
            provider.domain(source.scope["split"]),
            meta["name"],
            episode,
            "recheck",
            "degraded",
        ]
    )
    profiles = [[point] if lane == route else [] for lane in range(2)]
    return provider.request_packets(
        calls[meta["source"]],
        meta["name"],
        meta["plan"],
        episode,
        nonce,
        "degraded",
        profiles,
        target,
    )


def branch(source, t, point, slot, calls, saved):
    if slot == 0:
        packets = source.scope["rows"][t]["degraded"]
    elif saved is not None:
        packets = saved["packets"]
    else:
        packets = acquire(source, t, point, calls)
    bit = verify(source, t, point, packets)
    result = {"step": t, "point": point, "branch": slot, "bit": bit}
    if slot != 0:
        result["packets"] = packets
    if saved is not None:
        assert result == saved
    return result


def run(folder=None):
    assert b.decoder.sha256_file(study.PATH) == price.LOCK
    with np.load(study.PATH, allow_pickle=False) as f:
        steps, points = f["steps"], f["points"]
    old = b.fresh.read(PATH) if PATH.exists() else None
    if old is None:
        if folder is None:
            raise FileNotFoundError("Use --collect for initial acquisition")
        folder.mkdir(exist_ok=True, parents=True)
    records = []
    for i, v, entry, _ in history.entries(4, 16):
        for number, run_id in enumerate(history.source.replay.pilot.study.RUNS[:2]):
            provider.select_fixture(run_id)
            path = folder / f"{v}-{run_id}.json.gz" if folder is not None else None
            idx = len(records)
            cached = (
                old["records"][idx]
                if old
                else b.fresh.read(path)
                if path.exists()
                else None
            )
            profiles = []
            with provider.witnesses() if cached is None else nullcontext(None) as calls:
                for g, scope in enumerate(entry["data"]["groups"][str(run_id)]):
                    source = history.observed.Inspections(scope, None)
                    index = 32 * (i - 4) + 16 * number + g
                    observed = [
                        k for k, r in enumerate(scope["rows"]) if "degraded" in r
                    ]
                    assert observed == steps[index].tolist()
                    checks = []
                    for j, t in enumerate(observed):
                        target = source.surveys[t][2]
                        choices = [k for k in range(4) if k != target]
                        current = source.requests[t][2]
                        assert (
                            current == choices[points[index, j] - 1]
                            and "current" in scope["rows"][t]["query"]
                        )
                        order = [current] + [k for k in choices if k != current]
                        alternatives = []
                        for slot, point in enumerate(order):
                            saved = cached["profiles"][g][j][slot] if cached else None
                            alternatives.append(
                                branch(source, t, point, slot, calls, saved)
                            )
                        checks.append(alternatives)
                    profiles.append(checks)
            assert len(profiles) == 16
            result = {"version": v, "fixture": run_id, "profiles": profiles}
            if cached is None:
                b.fresh.write(path, result)
                assert b.fresh.read(path) == result
            else:
                assert cached == result
            records.append(result)
            print(v, run_id, len(records), flush=True)
    assert len(records) == 24
    doc = {"run": 1632, "source": price.LOCK, "records": records}
    if old is None:
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    torch.set_num_threads(1)
    doc = run(parser.parse_args().collect)
    print(b.decoder.sha256_file(PATH), study.timing.digest(doc))
