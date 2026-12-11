import argparse
from hashlib import sha256
from itertools import product
import json
from math import exp, isfinite
from pathlib import Path
from random import Random
import signal
import sys
from time import monotonic

import torch

from archive_triple_forecast import canonical
from causal_relation_memory import CausalRelationMemory
from causal_tool_validation import configured_world
from learned_relation_proposals import TOOLS, observe, restored, table
from qwen35_checkpoint import MODEL, REVISION, load_checkpoint
from qwen_joint_triple_transfer import RESULTS
from qwen_physical_lora import encode, logits


CAP = 420
DESCRIPTIONS = (
    ("the hash computed from the payload differs from its recorded checksum",
     "the progress bar uses square brackets", "the report puts its section headings in bold",
     "the viewer sorts the output filenames alphabetically"),
    ("the recomputed digest of the stored record disagrees with the reference digest",
     "the report is displayed with a light background", "the duration is printed in seconds",
     "the list is printed with numbered rows"),
    ("the fingerprint of the decoded content no longer matches its recorded fingerprint",
     "a heading on the status panel is centered", "the batch name is printed in uppercase",
     "the window is opened in full screen mode"),
    ("the stored data bytes produce a checksum different from the expected one",
     "the filename column is left aligned", "the progress message ends in a period",
     "the report orders its display labels by length"),
)
NATIVE = {
    "json-decoder": (
        "Python is decoding JSON that may have a literal control character inside a quoted string.",
        ("JSON string decoding uses strict mode", "the decoder disallows literal control characters in strings",
         "the parser's strict option is enabled"),
    ),
    "csv-reader": (
        "Python is reading CSV that may end inside a quoted field before the closing quote.",
        ("the CSV reader runs in strict mode", "the CSV parser rejects malformed quoted fields",
         "the reader has its strict CSV option enabled"),
    ),
    "sqlite-foreign-keys": (
        "SQLite is inserting a child record whose parent key might not exist.",
        ("SQLite enforces foreign key constraints", "checking references to parent rows is enabled",
         "foreign key enforcement is turned on for the connection"),
    ),
}
NATIVE_DISTRACTORS = (
    ("progress is shown with a percentage", "the output window uses a dark background", "the report headings are centered"),
    ("the summary is displayed with numbered lines", "the report uses bold labels", "the progress text ends in a period"),
    ("the output table is rendered with cell borders", "status panel labels are alphabetized", "the report column titles are blue"),
)


def cases(native):
    templates = product(NATIVE, range(3), range(4)) if native else product(TOOLS, range(len(DESCRIPTIONS)), range(4))
    for tool, wording, rotation in templates:
        name = f"{tool}/{wording}/{rotation}"
        if native:
            observed, rules, _, reader = configured_world(tool, f"rtm/186/held/{tool}/{wording}", 4)
            question, hints = NATIVE[tool]
            descriptions = (hints[wording], *NATIVE_DISTRACTORS[wording])
        else:
            rng = Random(f"rtm/184/held/{tool}/{wording}")
            def reader(rule, bits, *, tool=tool):
                return observe(tool, rule, bits)
            observed, rules, _ = table(7, 4, "and", rng, reader)
            question = f"A tool verifies the integrity of a stored {tool.upper()} record."
            descriptions = DESCRIPTIONS[wording]
        fields = descriptions[-rotation:] + descriptions[:-rotation] if rotation else descriptions
        yield name, observed, rules, question, fields, rules[rotation], rules[(rotation + 1) % 4], reader


def prompts(native):
    for name, _, _, question, fields, _, _, _ in cases(native):
        for index, description in enumerate(fields):
            context = f"{question} The condition is that {description}."
            if native:
                yield (name, index, 0), f"{context} Can this condition affect whether validation rejects the input? Answer:"
            else:
                yield (name, index, 0), f"{context} Could this condition directly determine integrity check failure? Answer:"
                yield (name, index, 1), f"{context} Is this condition unrelated to integrity check failure? Answer:"


@torch.inference_mode()
def yes_no_odds(checkpoint, prompts):
    model, tokenizer = load_checkpoint(checkpoint)
    tokenizer.padding_side = "left"
    numbers = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(ids) == 1 for ids in numbers) and numbers[0] != numbers[1]
    ids = [row[0] for row in numbers]
    unique = list(dict.fromkeys(prompts))
    scores = {}
    for offset in range(0, len(unique), 16):
        chunk = unique[offset:offset + 16]
        batch = encode(tokenizer, chunk)
        values = logits(model, batch)[:, ids].diff(dim=1).flatten().double().tolist()
        scores.update(zip(chunk, values, strict=True))
        print(f"language prior {offset + len(chunk)}/{len(unique)}", flush=True, file=sys.stderr)
    return scores


def measure(checkpoint, native):
    requests = list(prompts(native))
    scores = yes_no_odds(checkpoint, (prompt for _, prompt in requests))
    result = {}
    for (name, index, wording), prompt in requests:
        result.setdefault(name, [[None] * (1 if native else 2) for _ in range(4)])[index][wording] = scores[prompt]
    return result


def evaluate(log_odds, propose, native):
    counts = {arm: {kind: {"correct": 0, "abstained": 0, "false": 0} for kind in ("aligned", "misleading")}
              for arm in ("noPrior", "languagePrior")}
    rows = []
    for name, observed, candidates, _, _, aligned, misleading, reader in cases(native):
        odds = log_odds[name]
        assert len(odds) == 4 and all(len(row) == (1 if native else 2) and all(isfinite(value) for value in row) for row in odds)
        evidence = [row[0] if native else (row[0] - row[1]) / 2 for row in odds]
        # Only the prior over a uniquely resolvable outcome breaks a balanced-probe tie.
        prior = {rule: exp(score - max(evidence)) for rule, score in zip(candidates, evidence, strict=True)}
        table_rows = []
        for kind, truth in (("aligned", aligned), ("misleading", misleading)):
            for arm, priorities in (("noPrior", None), ("languagePrior", prior)):
                memory = CausalRelationMemory(observed, propose)
                assert list(memory.proposals) == candidates
                checks = memory.confirm(lambda bits: reader(truth, bits), range(7), 1, prior=priorities)
                result = memory.read()
                confirmed = result.rule if result is not None else None
                metric = "correct" if confirmed == truth else "abstained" if confirmed is None else "false"
                counts[arm][kind][metric] += 1
                table_rows.append((kind, arm, truth, confirmed, checks))
        rows.append({"case": name, "decisions": table_rows})
    assert len(rows) == len(log_odds) == (36 if native else 32)
    baseline = counts["noPrior"]["aligned"]["correct"]
    gain = counts["languagePrior"]["aligned"]["correct"] - baseline
    false = sum(count["false"] for arms in counts.values() for count in arms.values())
    return {"summary": counts, "gain": gain, "randomExpected": len(rows) // 4, "traces": rows,
            "keep": gain >= 12 and counts["languagePrior"]["aligned"]["correct"] >= (27 if native else 24) and false == 0}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(4)
    proposal_bytes = (RESULTS / "rtm-autoresearch-182.json").read_bytes()
    proposal = json.loads(proposal_bytes)
    assert proposal["run"] == "182" and proposal["scores"]["keep"]
    identity = {"run": "186" if args.native else "184", "model": MODEL, "revision": REVISION,
                "proposalDigest": sha256(proposal_bytes).hexdigest()}
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        log_odds = measure(args.checkpoint, args.native)
        record = {**identity, "seconds": monotonic() - started, "odds": log_odds}
    assert all(record[key] == value for key, value in identity.items())
    assert 0 < record["seconds"] <= CAP
    scores = evaluate(record["odds"], restored(proposal["weights"]["learned"]).propose, args.native)
    if args.verify:
        assert json.loads(canonical(scores)) == record["scores"]
    else:
        print(canonical({**record, "scores": scores}).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
