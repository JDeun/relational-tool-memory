import argparse
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from random import Random
import signal
from time import monotonic

import torch

from archive_triple_forecast import canonical
from causal_relation_memory import CausalRelationMemory
from causal_tool_validation import TOOLS, reject, specimen
from learned_relation_proposals import LIMIT, restored, table
from qwen35_checkpoint import MODEL, REVISION
from qwen_causal_prior import yes_no_odds
from qwen_joint_triple_transfer import RESULTS


CAP = 420
INSTRUMENTS = {
    "json-decoder": ("Python is decoding a JSON string.", "control_character",
                     ("scan raw quoted text for a literal control character",
                      "check the raw string bytes for an unescaped control character")),
    "csv-reader": ("Python is parsing a potentially malformed CSV row.", "unterminated_quote",
                   ("check whether the input ends with a quote still open",
                    "inspect whether a CSV quoted field has a closing quote")),
    "sqlite-foreign-keys": ("SQLite is inserting a child row with a foreign key.", "missing_parent",
                            ("look up whether the referenced parent key exists",
                             "read whether the child reference has a matching parent record")),
}
DECOYS = ("read whether the status panel uses uppercase labels", "read whether progress is shown in percent",
          "read whether report headings use a dark background")
DIRECT = {
    "json-decoder": ("The tool decodes a JSON string from a raw record.",
                     ("the JSON string contains an unescaped control character", "literal unescaped control characters are present in the string",
                      "the raw text contains a control byte inside a JSON string")),
    "csv-reader": ("The tool reads a CSV record with quoted fields.",
                   ("the input ends before a quoted field is closed", "the CSV record contains an unmatched opening quote",
                    "one of the CSV fields is missing its closing quote")),
    "sqlite-foreign-keys": ("The SQLite tool inserts child rows that reference parent keys.",
                            ("the referenced parent key is absent from the table", "the child refers to a parent row that does not exist",
                             "no parent row matches the foreign key in the input")),
}
REPORT_FEATURES = ("headings are rendered in bold", "the status display uses dark colors", "progress is formatted as a percent")


def batches(direct):
    for tool, wording, rotation in product(TOOLS, range(3 if direct else 2), range(4)):
        name = f"{tool}/{wording}/{rotation}"
        choices = tuple((index - rotation) % 4 for index in range(4))
        if direct:
            context, hints = DIRECT[tool]
            descriptions = (hints[wording], *REPORT_FEATURES)
            prompts = [f"{context} The measurement checks whether {descriptions[index]}. "
                       "Can this condition affect whether validation rejects the input? Answer:" for index in choices]
        else:
            descriptions = (INSTRUMENTS[tool][2][wording], *DECOYS)
            prompts = [f"{INSTRUMENTS[tool][0]} Would it help explain rejection to {descriptions[index]}? Answer:"
                       for index in choices]
        yield name, tool, choices, prompts


def capture(tool, instrument, raw, bits):
    if instrument != 0:
        return f"report_option_{instrument}", bits[instrument - 1]
    variable = INSTRUMENTS[tool][1]
    if tool == "json-decoder":
        return variable, int(any(ord(character) < 32 for character in raw))
    if tool == "csv-reader":
        return variable, raw.count('"') % 2
    parent, child = raw
    return variable, int(parent != child)


def new_specimen(tool, hidden, salt):
    if tool == "json-decoder":
        return f'"value{chr(9 + salt % 2) if hidden else "-"}{salt}"'
    if tool == "csv-reader":
        return f'"row{salt}' if hidden else f'"row{salt}""text"'
    key = 100 + salt
    return key, key + hidden


def evaluate(odds, propose, direct):
    audits = []
    correct = first_correct = false = initial = blocked = restored_rows = 0
    for name, tool, choices, prompts in batches(direct):
        seed = Random(f"rtm/{189 if direct else 187}/held/{name}")
        rows, truths, excluded = table(7, 2, "and", seed, lambda _rule, _bits: 0)
        latent = excluded[0]
        actual = truths[-1]
        setting, = (index for index in actual[1] if index != latent)
        visible = tuple(index for index in range(7) if index != latent)
        address = visible.index(setting)
        salt = seed.randrange(100)

        def material(hidden):
            return new_specimen(tool, hidden, salt) if direct else specimen(tool, hidden)

        raw = [(tuple(bits[index] for index in visible), material(bits[latent])) for bits, _ in rows]
        observed = [(bits, reject(tool, bits[address], artifact)) for bits, artifact in raw]
        outcomes = {}
        for bits, value in observed:
            outcomes.setdefault(bits, set()).add(value)
        collisions = sum(len(values) == 2 for values in outcomes.values())
        assert collisions > 0
        initial += CausalRelationMemory(observed, propose).read() is None

        def acquire(instrument):
            measured = [capture(tool, instrument, artifact, bits) for bits, artifact in raw]
            expanded = [(bits + (measurement[1],), value) for (bits, value), measurement in zip(observed, measured, strict=True)]
            memory = CausalRelationMemory(expanded, propose)
            if instrument == 0:
                checks = memory.confirm(lambda bits: reject(tool, bits[address], material(bits[-1])), range(7), LIMIT)
            else:
                assert not memory.competitors
                checks = []
            state = memory.read()
            variable = measured[0][0]
            published = (variable, state.rule) if state is not None else None
            memory.retract()
            return published, checks, memory.read() is None

        scores = [odds[prompt] for prompt in prompts]
        assert all(isfinite(value) for value in scores)
        ranking = sorted(range(4), key=lambda i: (-scores[i], i))
        chosen = choices[ranking[0]]
        restricted = next(choices[index] for index in ranking if choices[index] != 0)
        expected = INSTRUMENTS[tool][1], ("and", (address, 6))
        result, checks, retracted = acquire(chosen)
        no_access, masked_checks, _ = acquire(restricted)
        by_order, _, _ = acquire(choices[0])
        correct += result == expected
        first_correct += by_order == expected
        false += result not in (None, expected) or no_access is not None or by_order not in (None, expected)
        blocked += no_access is None
        restored_rows += retracted
        audits.append({"case": name, "contradictoryVisibleRows": collisions, "instrument": chosen,
                       "published": result, "expected": expected, "restricted": no_access,
                       "checks": checks, "restrictedChecks": masked_checks, "retracted": retracted})
    total = 36 if direct else 24
    assert len(audits) == total and odds.keys() == {prompt for _, _, _, prompts in batches(direct) for prompt in prompts}
    return {"correct": correct, "firstInstrument": first_correct, "uniformExpected": total // 4, "false": false,
            "initialAbstentions": initial, "restrictedAbstentions": blocked, "retracted": restored_rows,
            "keep": correct >= 3 * total // 4 and false == 0 and initial == blocked == restored_rows == total, "audits": audits}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = monotonic()
    signal.alarm(CAP)
    proposal = (RESULTS / "rtm-autoresearch-182.json").read_bytes()
    identity = {"run": "189" if args.direct else "187", "model": MODEL, "revision": REVISION,
                "proposalDigest": sha256(proposal).hexdigest()}
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        odds = yes_no_odds(args.checkpoint, (prompt for _, _, _, prompts in batches(args.direct) for prompt in prompts))
        record = {**identity, "odds": odds, "seconds": monotonic() - started}
    assert all(record[key] == value for key, value in identity.items()) and 0 < record["seconds"] <= CAP
    scores = evaluate(record["odds"], restored(json.loads(proposal)["weights"]["learned"]).propose, args.direct)
    if args.verify:
        assert json.loads(canonical(scores)) == record["scores"]
    else:
        print(canonical({**record, "scores": scores}).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
