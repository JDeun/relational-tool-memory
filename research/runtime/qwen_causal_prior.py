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


def cases():
    for tool, wording, rotation in product(TOOLS, range(len(DESCRIPTIONS)), range(4)):
        name = f"{tool}/{wording}/{rotation}"
        rng = Random(f"rtm/184/held/{tool}/{wording}")
        observed, rules, _ = table(7, 4, "and", rng, lambda rule, bits: observe(tool, rule, bits))
        descriptions = DESCRIPTIONS[wording]
        fields = descriptions[-rotation:] + descriptions[:-rotation] if rotation else descriptions
        yield name, tool, observed, rules, fields, rules[rotation], rules[(rotation + 1) % 4]


def prompts():
    for name, tool, _, _, fields, _, _ in cases():
        for index, description in enumerate(fields):
            context = f"A tool verifies the integrity of a stored {tool.upper()} record. The condition is that {description}."
            yield (name, index, 0), f"{context} Could this condition directly determine integrity check failure? Answer:"
            yield (name, index, 1), f"{context} Is this condition unrelated to integrity check failure? Answer:"


@torch.inference_mode()
def measure(checkpoint):
    model, tokenizer = load_checkpoint(checkpoint)
    tokenizer.padding_side = "left"
    numbers = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(ids) == 1 for ids in numbers) and numbers[0] != numbers[1]
    ids = [row[0] for row in numbers]
    requests = list(prompts())
    unique = list(dict.fromkeys(prompt for _, prompt in requests))
    scores = {}
    for offset in range(0, len(unique), 16):
        chunk = unique[offset:offset + 16]
        batch = encode(tokenizer, chunk)
        values = logits(model, batch)[:, ids].diff(dim=1).flatten().double().tolist()
        scores.update(zip(chunk, values, strict=True))
        print(f"language prior {offset + len(chunk)}/{len(unique)}", flush=True, file=sys.stderr)
    result = {}
    for (name, index, wording), prompt in requests:
        result.setdefault(name, [[None, None] for _ in range(4)])[index][wording] = scores[prompt]
    return result


def evaluate(log_odds, propose):
    counts = {arm: {kind: {"correct": 0, "abstained": 0, "false": 0} for kind in ("aligned", "misleading")}
              for arm in ("noPrior", "languagePrior")}
    rows = []
    for name, tool, observed, candidates, _, aligned, misleading in cases():
        odds = log_odds[name]
        assert len(odds) == 4 and all(len(row) == 2 and all(isfinite(value) for value in row) for row in odds)
        evidence = [(positive - negative) / 2 for positive, negative in odds]
        # Only the prior over a uniquely resolvable outcome breaks a balanced-probe tie.
        prior = {rule: exp(score - max(evidence)) for rule, score in zip(candidates, evidence, strict=True)}
        table_rows = []
        for kind, truth in (("aligned", aligned), ("misleading", misleading)):
            for arm, priorities in (("noPrior", None), ("languagePrior", prior)):
                memory = CausalRelationMemory(observed, propose)
                assert list(memory.proposals) == candidates
                checks = memory.confirm(lambda bits: observe(tool, truth, bits), range(7), 1, prior=priorities)
                result = memory.read()
                confirmed = result.rule if result is not None else None
                metric = "correct" if confirmed == truth else "abstained" if confirmed is None else "false"
                counts[arm][kind][metric] += 1
                table_rows.append((kind, arm, truth, confirmed, checks))
        rows.append({"case": name, "decisions": table_rows})
    assert len(rows) == len(log_odds) == 32
    baseline = counts["noPrior"]["aligned"]["correct"]
    gain = counts["languagePrior"]["aligned"]["correct"] - baseline
    false = sum(count["false"] for arms in counts.values() for count in arms.values())
    return {"summary": counts, "gain": gain, "randomExpected": 8, "traces": rows,
            "keep": gain >= 12 and counts["languagePrior"]["aligned"]["correct"] >= 24 and false == 0}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    args = parser.parse_args()
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(4)
    proposal_bytes = (RESULTS / "rtm-autoresearch-182.json").read_bytes()
    proposal = json.loads(proposal_bytes)
    assert proposal["run"] == "182" and proposal["scores"]["keep"]
    identity = {"run": "184", "model": MODEL, "revision": REVISION, "proposalDigest": sha256(proposal_bytes).hexdigest()}
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        log_odds = measure(args.checkpoint)
        record = {**identity, "seconds": monotonic() - started, "odds": log_odds}
    assert all(record[key] == value for key, value in identity.items())
    assert 0 < record["seconds"] <= CAP
    scores = evaluate(record["odds"], restored(proposal["weights"]["learned"]).propose)
    if args.verify:
        assert json.loads(canonical(scores)) == record["scores"]
    else:
        print(canonical({**record, "scores": scores}).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
