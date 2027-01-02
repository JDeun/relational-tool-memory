"""Produce decision tapes without reading test labels into the policy."""

import hashlib
import json
import sqlite3
import sys

import torch
from rtm_migration_gate498 import distill, encode, evaluate, index, signature
from rtm_migration_tutor498 import OBS, collect, feature, fit, holdout, teach
from rtm_migration_world498 import execute, witness
from rtm_order_dp498 import ALL, actions, plan
from rtm_qwen3_stream import DIGEST

METHODS = (
    "direct",
    "no_probe",
    "pooled",
    "recent",
    "copy",
    "base",
    "internal",
    "external",
    "linear",
    "post",
    "absent",
    "wrong",
    "direct_wrong",
)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def source(bank, history, p, record, method):
    if method in ("pooled", "absent"):
        return bank[p, -1]
    if method == "recent":
        last = next(row for row in reversed(history) if row[:2] == [p, record])
        found = 4 * OBS.index(last[2]) + OBS.index(last[3])
        return tuple(97 if j == found else 1 for j in range(16))
    return bank[p, OBS.index(record)]


class Reader:
    def __init__(self, gates, internal, post):
        self.networks = (gates, internal, post)
        self.verified = set()
        self.unfolded = 0
        self.max_diff = 0.0
        self.disagreements = 0
        self.count = 0

    def choose(self, node, stage, left, w, valid, lang, method, held=True):
        legal = actions(node)
        if method == "copy":
            return "B", []
        if method in ("direct", "pooled", "recent", "direct_wrong", "no_probe"):
            q = plan(node, stage, left, w, valid, probe=method != "no_probe")
            return legal[q.index(max(q))], list(q)
        i = index(node, lang, held)
        outputs, code, delta = evaluate(
            *self.networks, i, feature(stage, left, w, valid)
        )
        a, b = outputs["internal"], outputs["external"]
        self.count += 1
        self.max_diff = max(self.max_diff, float((a - b).abs().max()))
        self.disagreements += int(a[: len(legal)].argmax() != b[: len(legal)].argmax())
        # Check full uncontracted decoder on the first occurrence per public
        # prompt, stage and budget. Never change a choice based on the check.
        if (i, stage, left) not in self.verified:
            raw = self.networks[0].unfolded(i, delta)
            self.verified.add((i, stage, left))
            self.unfolded += int(raw[: len(legal)].argmax() != a[: len(legal)].argmax())
        k = "internal" if method in ("wrong", "absent") else method
        z = outputs[k][: len(legal)]
        return legal[int(z.argmax())], [code, signature(delta), z.tolist()]


def episode(item, record, method, bank, history, reader):
    seed, p, _, cap, _, lang, pair = item
    initial = source(bank, history, p, record, method)
    values = []

    def choose(node, stage, left, w, valid):
        action, data = reader.choose(node, stage, left, w, valid, lang, method)
        values.append(data)
        return action

    trace = execute(pair, seed + 1, cap, initial, choose)
    trace["values"] = values
    return trace


def corrected(item, record, bad, bank, history, reader):
    # Full re-execution from observations, without saving a copy of a previous state.
    log = {"past": bad}
    replay = []
    for old in (bad, record, bad, record):
        log["past"] = old
        replay.append(episode(item, log["past"], "internal", bank, history, reader))
    assert replay[0] == replay[2] and replay[1] == replay[3]
    return replay[0], replay[1], [digest(x) for x in replay]


def controls(reader, bank):
    rows = []
    for i in range(12, 20):
        for h in range(4):
            f = feature(0, 6, bank[0, h], ALL)
            outputs, _, _ = evaluate(*reader.networks, i, f)
            rows.append({k: int(v.argmax()) for k, v in outputs.items()})
    return rows


@torch.no_grad()
def study(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(494401001)
    journal = collect()
    bank = fit(journal)
    examples = list(teach(bank))
    gates, lengths = encode(tag)
    with torch.enable_grad():
        reader = Reader(
            gates, distill(gates, examples, False), distill(gates, examples, True)
        )
    general = controls(reader, bank)
    cases = []
    for rep in range(2):
        for item in holdout(rep):
            seed, _p, h, _cap, _shift, _lang, _pair = item
            old = witness("CDIS"[h], seed)
            damaged = OBS[(OBS.index(old) + 1) % 4]
            wrong, clean, hashes = corrected(item, old, damaged, bank, journal, reader)
            tapes = {"wrong": wrong, "internal": clean}
            for m in METHODS:
                if m not in tapes:
                    evidence = damaged if m == "direct_wrong" else old
                    tapes[m] = episode(item, evidence, m, bank, journal, reader)
            cases.append(
                {
                    "rep": rep,
                    "item": item,
                    "old": old,
                    "recovery": hashes,
                    "tapes": tapes,
                }
            )
    return {
        "model": DIGEST[tag],
        "sqlite": sqlite3.sqlite_version,
        "calibration": journal,
        "support_size": len(examples),
        "lengths": lengths,
        "general": general,
        "channels": gates.idx.tolist(),
        "networks": [
            {name: signature(t) for name, t in net.state_dict().items()}
            for net in reader.networks[1:]
        ],
        "cases": cases,
        "audit": {
            "decisions": reader.count,
            "peak_logit_difference": reader.max_diff,
            "disagreements": reader.disagreements,
            "unfolded": len(reader.verified),
            "unfolded_disagreements": reader.unfolded,
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(sys.argv[1]), separators=(",", ":"), sort_keys=True, allow_nan=False
        )
    )
