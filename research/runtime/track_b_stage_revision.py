import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from statistics import median
from time import monotonic

import torch

from track_b_moment_initialization import role_signals
from track_b_role_readout import slot_fixture
from track_b_serial_pipeline import TEST_CODEC, TRAIN_CODEC, encode_record, fit_stage_reader, parse, stage_probabilities, uncompress
from two_mode_factorized import verify_or_print


POLICIES = ("scoped", "keepAll", "resetAll", "directScoped")


@dataclass(frozen=True)
class Observation:
    capture: int
    stage: int
    scope: int
    direction: int
    failed: int
    revision: int = 1


class StageHistory:
    def __init__(self):
        self.latest = {}
        self.counts = {}

    def record(self, new):
        old = self.latest.get(new.capture)
        key = new.stage, new.scope
        if old is not None:
            assert replace(old, failed=new.failed, revision=new.revision) == new
            if new == old:
                return
            assert new.revision == old.revision + 1
        else:
            assert new.revision == 1
        values = self.counts.setdefault(key, [0, 0])
        if old is not None:
            values[old.direction] -= 2 * old.failed - 1
        values[new.direction] += 2 * new.failed - 1
        self.latest[new.capture] = new

    def snapshot(self, policy, scopes):
        if policy == "scoped":
            return tuple(tuple(self.counts.get((stage, scope), (0, 0))) for stage, scope in enumerate(scopes))
        selected = list(self.latest.values())
        if policy == "resetAll" and any(scopes):
            selected = [row for row in selected if row.capture == 4]
        assert policy in ("keepAll", "resetAll")
        stats = [[0, 0], [0, 0]]
        for row in selected:
            stats[row.stage][row.direction] += 2 * row.failed - 1
        return tuple(tuple(row) for row in stats)


def physical_revisions(split, count, rates):
    train = split == "train"
    codecs = TRAIN_CODEC if train else TEST_CODEC
    delimiters = (",", ";") if train else ("\t", "|")
    call_counts = {"decompress": 0, "parse": 0}
    data = []
    for i in range(count):
        draw = hashlib.sha256(f"rtm/stage-revision/106/{split}/{i}".encode()).digest()
        old_modes = (draw[0] & 1, draw[1] & 1)
        new_modes = (draw[2] & 1, draw[3] & 1)
        fresh_stage, fresh_direction = draw[4] & 1, draw[5] & 1
        scopes = tuple(int(split == "both" or (split != "unchanged" and stage == fresh_stage)) for stage in range(2))
        current_modes = tuple(new_modes[stage] if scope else old_modes[stage] for stage, scope in enumerate(scopes))
        cells = [[draw[11:21].hex(), draw[21:].hex()]]
        old = encode_record(codecs, delimiters, *old_modes, cells)
        current = encode_record(codecs, delimiters, *current_modes, cells)
        history = StageHistory()

        def observed(capture, stage, direction, scope, source, revision=1):
            actual = direction ^ int(draw[6 + capture] < 16 * rates[stage])
            payload, packet = source
            if stage == 0:
                failed = uncompress(codecs, call_counts, packet, actual) != payload
            else:
                failed = not parse(delimiters, call_counts, payload, actual, cells)
            return Observation(capture, stage, scope, direction, int(failed), revision)

        for capture in range(4):
            stage, direction = divmod(capture, 2)
            history.record(observed(capture, stage, direction, 0, old))
        fresh = observed(4, fresh_stage, fresh_direction, scopes[fresh_stage], current)
        history.record(fresh)
        clean = {policy: history.snapshot(policy, scopes) for policy in POLICIES[:3]}
        repaired = dirty = None
        if not train:
            erroneous = replace(fresh, revision=2, failed=fresh.failed ^ 1)
            history.record(erroneous)
            dirty = history.snapshot("scoped", scopes)
            preserved = {key: tuple(value) for key, value in history.counts.items() if key != (fresh.stage, fresh.scope)}
            correction = observed(4, fresh_stage, fresh_direction, scopes[fresh_stage], current, revision=3)
            history.record(correction)
            history.record(correction)
            repaired = history.snapshot("scoped", scopes)
            assert repaired == clean["scoped"] and len(history.latest) == 5
            assert all(tuple(history.counts[key]) == value for key, value in preserved.items())
        query = i % 3 if train else 3
        decoded = uncompress(codecs, call_counts, current[1], query >> 1)
        outcome = int(decoded is None or not parse(delimiters, call_counts, decoded, query & 1, cells))
        assert outcome == int(current_modes[0] != query >> 1 or current_modes[1] != query & 1)
        data.append({**clean, "dirty": dirty, "restored": repaired, "query": query, "target": outcome})

    digest = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
    return data, {"episodes": count, "noiseSixteenths": list(rates), "calls": call_counts, "digest": digest}


def experiment():
    started = monotonic()
    train, metadata = physical_revisions("train", 3072, (1, 2))
    features = torch.tensor([row["scoped"] for row in train], dtype=torch.float64)
    counts = torch.zeros((len(train), 3, 2), dtype=torch.float64)
    for i, row in enumerate(train):
        counts[i, row["query"], row["target"]] = 1
    assert counts.sum(dim=(0, 2)).tolist() == [1024, 1024, 1024]
    heldout = []
    for split, n, rates in (("nominal", 1024, (1, 2)), ("shifted", 1024, (2, 3)),
                            ("unchanged", 256, (1, 2)), ("both", 256, (1, 2))):
        rows, details = physical_revisions(split, n, rates)
        tensor = {key: torch.tensor([row[key] for row in rows], dtype=torch.float64) for key in (*POLICIES[:3], "dirty", "restored")}
        heldout.append(({"split": split, **details, "runs": []}, tensor, torch.tensor([row["target"] for row in rows])))

    fits = []
    for seed, signals in role_signals(slot_fixture()).items():
        kernel = -signals["clean"][0]
        assert (kernel > 0).all()
        patterns = torch.tensor([[2 * (n >> i & 1) - 1 for i in range(4)] for n in range(16)]).reshape(16, 2, 2)
        assert torch.allclose(patterns * kernel, signals["clean"], atol=1e-12, rtol=0)
        slot_fit = fit_stage_reader(seed, features * kernel, counts, direct=False)
        direct_fit = fit_stage_reader(seed, features, counts, direct=True)
        slot_params = torch.tensor(slot_fit["params"], dtype=torch.float64)
        direct_params = torch.tensor(direct_fit["params"], dtype=torch.float64)
        fits.append({"seed": seed, "slot": slot_fit["training"], "direct": direct_fit["training"]})
        for details, inputs, target in heldout:
            forecasts = {key: stage_probabilities(slot_params, value * kernel, direct=False)[:, 3, 1] for key, value in inputs.items()}
            forecasts["directScoped"] = stage_probabilities(direct_params, inputs["scoped"], direct=True)[:, 3, 1]
            repair = (forecasts["scoped"] - forecasts["restored"]).abs().max().item()
            if details["split"] == "unchanged":
                assert torch.equal(forecasts["scoped"], forecasts["keepAll"])
            if details["split"] == "both":
                assert torch.equal(forecasts["scoped"], forecasts["resetAll"])
            scores = {key: (2 * (value - target).square()).mean().item() for key, value in forecasts.items()}
            details["runs"].append({"seed": seed, "repairError": repair, "brier": scores})

    splits = [details for details, _, _ in heldout]
    for row in splits:
        row["median"] = {policy: median(result["brier"][policy] for result in row["runs"]) for policy in (*POLICIES, "dirty", "restored")}
    keep = all(row["median"][arm] - row["median"]["scoped"] >= 0.02 for row in splits[:2] for arm in ("keepAll", "resetAll"))
    keep = keep and all(row["median"]["scoped"] - row["median"]["directScoped"] <= 0.02 for row in splits[:2])
    keep = keep and all(run["repairError"] <= 1e-6 for row in splits for run in row["runs"])
    assert monotonic() - started <= 120
    return {"run": "106", "keepScoped": keep, "training": metadata, "splits": splits, "fits": fits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    torch.set_num_threads(4)
    verify_or_print(experiment(), parser.parse_args().verify)
