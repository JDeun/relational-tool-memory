"""Emit raw logits only. The separate verifier carries all outcome definitions."""

import hashlib
import json
import sys
from importlib.metadata import version

import torch
from rtm_bridge_engine import execute, project
from rtm_bridge_prompts import construct
from rtm_bridge_select import FILE, head
from rtm_bridge_store import observe
from rtm_qwen3_stream import DIGEST, load


@torch.no_grad()
def trial(tag):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = load(tag)
    c, tok, _ = model
    data = FILE.read_bytes()
    cases = json.loads(data)["cases"]
    groups = []
    records = []
    logs = []
    for case in cases:
        events, values = observe(case)
        groups.append(construct(case, values))
        records.append(values)
        logs.append({"id": case["id"], "events": events})
    answer, locations, audits = execute(model, groups, records)
    targets = []
    for case in cases:
        a, b = case["heads"]
        k = case["copy"]
        assert [[head(tok, t) for t in pair] for pair in case["names"]] == [
            a,
            b,
        ] and head(tok, case["subject"]) == k
        targets.append([a, b, b, [k, 0 if k else 1]])
    scores = project(model, answer, locations, targets)
    for entry, audit, raw in zip(logs, audits, scores, strict=True):
        entry.update(audit, scores=raw)
    return {
        "weights": DIGEST[tag],
        "tag": tag,
        "versions": {k: version(k) for k in ("gguf", "numpy", "torch", "transformers")},
        "cases_hash": hashlib.sha256(data).hexdigest(),
        "dim": c.hidden_size,
        "eps": c.rms_norm_eps,
        "logs": logs,
    }


if __name__ == "__main__":
    print(json.dumps(trial(sys.argv[1]), sort_keys=True, allow_nan=False))
