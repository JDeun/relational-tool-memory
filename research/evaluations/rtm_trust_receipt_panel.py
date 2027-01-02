"""R1468–83. Reconstruct four hypotheses without querying targets or opening receipts."""

import argparse
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import rtm_trust_four_states as four
import rtm_trust_receipt_fresh as fresh
import rtm_trust_shift_panel as old
import torch

panel, b, digest, root = four.p, four.b, four.digest, four.trial.root
OBS = root / "rtm-autoresearch-1468-observations.json.gz"
DATA = root / "rtm-autoresearch-1468-four.json.gz"
PAST = "683acc8df71b086eff316a602222c3a0ab88a8f0052d9704df5dcc3ade5104f1"


def cohort(v, data, weights, h, key):
    rows = []
    ids = []
    records = []
    direct = []
    errors = []
    with fresh.active(v):
        for _, _, origins, _ in panel.assigned(v, data):
            for i, o in enumerate(origins):
                records.append((o["events"] + [o["donor"]])[i]["instance"])
        for s, pair, j in four.held_pairs(v, data):
            ids.extend(q["query"]["attempt"] for q in s["rows"])
            w, p, z, drift = four.solve(weights, s, pair, j, h)
            rows.append((w, p, z))
            errors.append(drift)
            reference = []
            for side in range(2):
                a, c, d, factor, err = panel.read(
                    weights, s, pair, j ^ side, h, 1 + (v + len(rows)) % 63
                )
                odds = np.log(factor) + np.cumsum(d)
                expected = (a, c, np.exp(-np.logaddexp(0.0, -odds)))
                got = four.marginal(w, p, 1 + side)
                errors.extend(
                    float(abs(u - g).max()) for u, g in zip(expected, got, strict=True)
                )
                errors.append(err)
                reference.append(np.stack([c, a], -1))
            direct.append(np.stack(reference, 1))
    w, p, z = map(np.stack, zip(*rows, strict=True))
    assert w.shape == p.shape == (16, 64, 4)
    assert len(set(records)) == len(records) == 32 and len(set(ids)) == len(ids) == 1024
    assert max(errors) <= 1e-9
    return {
        "version": v,
        "source": digest(data),
        "training": key,
        "ids": ids,
        "instances": records,
        "mass": w.tolist(),
        "forecast": p.tolist(),
        "z": z.tolist(),
        "conditional": np.stack(direct).tolist(),
        "error": float(max(errors)),
    }


def history():
    previous = b.fresh.read(old.OBS)
    inputs = b.fresh.read(old.INPUT)
    assert digest(inputs) == PAST and digest(previous) == inputs["observations"]
    old_ids, old_records, _, _ = old.historical()
    old_ids.update(k for e in previous["entries"] for k in panel.plan.panel.attempts(e))
    old_records.update(
        k
        for e in inputs["entries"]
        for role in old.layout.ROLES
        for k in e[role]["instances"]
    )
    assert len(old_ids) == 291072 and len(old_records) == 1536
    return old_ids, old_records


def validate(events, states):
    old_ids, old_records = history()
    all_ids = []
    ids = []
    records = []
    for v, raw, state in zip(fresh.VERSIONS, events, states, strict=True):
        assert v == raw["version"] == state["version"] and state["source"] == digest(
            raw["data"]
        )
        assert state["error"] <= 1e-9
        candidates = panel.plan.panel.attempts(raw)
        assert len(candidates) == 2048 and set(state["ids"]).issubset(candidates)
        all_ids.extend(candidates)
        ids.extend(state["ids"])
        records.extend(state["instances"])
    assert len(set(all_ids)) == len(all_ids) == 32768 and old_ids.isdisjoint(all_ids)
    assert len(set(ids)) == len(ids) == 16384
    assert len(set(records)) == len(records) == 512 and old_records.isdisjoint(records)
    return {
        k: digest(sorted(v))
        for k, v in (
            ("oldIds", old_ids),
            ("oldRecords", old_records),
            ("candidates", all_ids),
            ("selected", ids),
            ("instances", records),
        )
    }


def flatten(rows):
    return {
        k: np.concatenate([e[k] for e in rows], axis=0)
        for k in ("mass", "forecast", "z", "conditional")
    }


def gather(folder):
    obs, rows = [], []
    for v in fresh.VERSIONS:
        obs.append(
            {"version": v, "data": b.fresh.read(folder / f"r{v}-unlabelled.json.gz")}
        )
        rows.append(b.fresh.read(folder / f"r{v}-states.json.gz"))
    checks = validate(obs, rows)
    events = {"run": 1468, "entries": obs, "checks": checks}
    return events, {"run": 1468, "entries": rows, "observations": digest(events)}


def build(folder):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h, key = panel.plan.panel.source.learn()
    start = monotonic()
    for v in fresh.VERSIONS:
        path = folder / f"r{v}-unlabelled.json.gz"
        cache = folder / f"r{v}-states.json.gz"
        log = folder / f"{v}.log"
        while not (
            path.is_file() and log.exists() and f"{v} observations " in log.read_text()
        ):
            if monotonic() - start > 5400:
                raise TimeoutError(v)
            sleep(5)
        raw = b.fresh.read(path)
        assert f"{v} observations {digest(raw)}" in log.read_text()
        if not cache.exists():
            b.fresh.write(cache, cohort(v, raw, weights, h[3:4], key))
        state = b.fresh.read(cache)
        assert state["source"] == digest(raw) and state["training"] == key
        print(v, state["error"], digest(state), flush=True)
    for dest, doc in zip((OBS, DATA), gather(folder), strict=True):
        if not dest.exists():
            b.fresh.write(dest, doc)
        assert b.fresh.read(dest) == doc
        print(dest.name, digest(doc), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
