"""Hold out four native tool implementations and gate learned transfer on local evidence."""

import argparse
from base64 import b32decode, b32encode
from binascii import Error as BinaryError
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
from statistics import mean
from time import monotonic
from xml.etree import ElementTree

from safetensors.torch import load_file

from rtm_discovered_learned_memory import measures, policy_source
from rtm_model.memory import RelationMemory
from rtm_model.qwen import PersistentRTM
from rtm_train_discovered_memory import evaluate
from rtm_unlogged_conditions import brier


def native_variant(db, kind, profile, malformed, defaults, effects, marker):
    a, b = measures(db, profile)
    u, v = effects[kind]
    strict = defaults[kind] ^ (a & u) ^ (b & v)
    try:
        if kind == 0:
            body = marker + ("\x01" if malformed else "")
            if not strict:
                body = body.replace("\x01", "")
            ElementTree.fromstring(f"<value>{body}</value>")
        elif kind == 1:
            with closing(sqlite3.connect(":memory:")) as table:
                table.execute("CREATE TABLE entries (label TEXT PRIMARY KEY)")
                table.execute("INSERT INTO entries (label) VALUES (?)", (marker,))
                if malformed:
                    sql = "INSERT INTO entries (label) VALUES (?)" if strict else "INSERT OR IGNORE INTO entries (label) VALUES (?)"
                    table.execute(sql, (marker,))
        elif kind == 2:
            encoded = b32encode(marker.encode()) + (b"@" if malformed else b"")
            b32decode(encoded if strict else encoded.rstrip(b"@"))
        else:
            raw = marker.encode("utf-16-le") + (b"\xff" if malformed else b"")
            raw.decode("utf-16-le", errors="strict" if strict else "replace")
    except (BinaryError, ElementTree.ParseError, sqlite3.IntegrityError, UnicodeDecodeError):
        return 1
    return 0


def trial(model, memory, db, index):
    row = evaluate(model, memory, None, db, index, split="new-native-332", execute_tool=native_variant)
    values = row["estimates"]
    locked = row["gated_by_local_evidence"]
    explicit = [local if stop else global_ for stop, local, global_ in zip(locked, values["separate_exact"], values["pooled_exact"], strict=True)]
    hybrid = [direct if stop else (direct + learned)/2 for stop, direct, learned in zip(locked, explicit, values["trained"], strict=True)]
    values.update(gated_direct=explicit, gated_learned=hybrid)
    row["scores"].update({name: brier(values[name], row["labels"])["brier"] for name in ("gated_direct", "gated_learned")})
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    with args.candidate.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="gated-discovery-332", warmup=False)
    memory = RelationMemory().eval().requires_grad_(False)
    memory.load_state_dict(load_file(args.candidate), strict=True)
    with closing(policy_source()) as db:
        rows = [trial(model, memory, db, index) for index in range(32)]
    reports = {name: {arm: mean(row["scores"][arm] for row in cohort) for arm in rows[0]["estimates"]}
               for name, cohort in (("shared", [row for row in rows if row["shared_policy"]]),
                                    ("different", [row for row in rows if not row["shared_policy"]]), ("all", rows))}
    overall = reports["all"]
    passed = (overall["gated_direct"] - overall["gated_learned"] >= .01
              and all(reports[name]["gated_learned"] <= min(reports[name]["gated_direct"], reports[name]["separate_exact"])+.02
                      for name in ("shared", "different")))
    print(json.dumps({"run": 332, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "candidate_sha256": digest, "reports": reports, "heldout": sum(row["heldout"] for row in rows),
                      "actual_interventions": sum(row["actual_interventions"] for row in rows),
                      "directly_gated": sum(sum(row["gated_by_local_evidence"]) for row in rows), "rows": rows,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
