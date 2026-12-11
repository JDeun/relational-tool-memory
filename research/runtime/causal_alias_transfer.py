import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
import signal
import sys
from time import monotonic
from xml.etree import ElementTree as ET

from archive_triple_forecast import canonical
from structured_causal_discovery import (
    CAP, DIGEST, MODEL, OPS, RULES, check_model, compatible, parse_proposals, predict, request_proposals, trial,
)


TOOLS = ("csv", "xml")
LIMIT = 3


def digest(value):
    return sha256(str(value).encode()).hexdigest()


def read(tool, truth, bits):
    if tool == "csv":
        stream = StringIO(newline="")
        csv.writer(stream).writerow([*bits, digest(0)])
        stream.seek(0)
        *decoded, expected = next(csv.reader(stream))
    else:
        assert tool == "xml"
        row = ET.Element("row")
        for bit in bits:
            ET.SubElement(row, "bit").text = str(bit)
        ET.SubElement(row, "digest").text = digest(0)
        restored = ET.fromstring(ET.tostring(row))
        decoded = [field.text for field in restored.findall("bit")]
        expected = restored.findtext("digest")
    fields = tuple(map(int, decoded))
    if truth[0] == "parity3":
        value = sum(fields[index] for index in truth[1]) % 2
    else:
        value = predict(truth, fields)
    return int(digest(value) != expected)


def space():
    for tool, op, shift in product(TOOLS, (*OPS, "parity3"), range(2)):
        anchor, *aliases = tuple(range(shift, 5)) + tuple(range(shift))
        if op == "parity3":
            inputs = [(left, repeated, other, repeated, left)
                      for left, repeated, other in product((0, 1), repeat=3)]
            inputs = sorted(bits[-shift:] + bits[:-shift] for bits in inputs) if shift else inputs
            truths = [(op, tuple(sorted((anchor, *aliases[:2]))))]
        else:
            inputs = sorted(tuple(left if index == anchor else repeated for index in range(5))
                            for left, repeated in product((0, 1), repeat=2))
            truths = sorted((op, tuple(sorted((anchor, index)))) for index in aliases)
        observed = [(bits, read(tool, truths[0], bits)) for bits in inputs]
        assert all(read(tool, rule, bits) == value for rule in truths for bits, value in observed)
        fits = sorted(rule for rule in RULES if compatible(rule, observed))
        assert fits == ([] if op == "parity3" else truths)
        yield f"{tool}/{op}/{shift}", tool, truths, observed, (anchor,), fits


def expand_aliases(candidates, observed):
    columns = tuple(zip(*(bits for bits, _ in observed)))
    aliases = [tuple(i for i, other in enumerate(columns) if column == other) for column in columns]
    expanded = set()
    for op, fields in candidates:
        for replacement in product(*(aliases[index] for index in fields)):
            rule = op, tuple(sorted(replacement))
            if rule in RULES:
                expanded.add(rule)
    return sorted(expanded)


def summarize(cases, arm):
    correct = false = abstained = revised = errors = longest = 0
    for row in cases:
        result = row[arm]
        confirmed = result["confirmed"]
        if row["setting"] == "identifiable":
            correct += confirmed == row["truth"]
            false += confirmed is not None and confirmed != row["truth"]
        else:
            abstained += confirmed is None
            false += confirmed is not None
        if result["revision"] is not None:
            revised += 1
            errors += not result["revision"]["exact"]
        longest = max(longest, len(result["probes"]))
    return {"correct": correct, "falseConfirmations": false, "requiredAbstentions": abstained,
            "revisions": revised, "revisionErrors": errors, "maxChecks": longest}


def evaluate(responses):
    cases, tables = [], []
    for name, tool, truths, observed, blocked, fits in space():
        proposals = [rule for rule in parse_proposals(responses[name]) if compatible(rule, observed)]
        expanded = expand_aliases(proposals, observed)
        assert set(expanded).issubset(fits)
        tables.append({"name": name, "observed": observed, "raw": proposals, "expanded": expanded, "oracle": fits})
        for rule in truths:
            settings = ("unknown",) if rule[0] == "parity3" else ("identifiable", "blocked")
            for setting in settings:
                allowed = blocked if setting == "blocked" else range(5)
                trials = {arm: trial(tool, rule, candidates, observed, allowed, observer=read, limit=LIMIT)
                          for arm, candidates in (("raw", proposals), ("expanded", expanded), ("oracle", fits))}
                assert trials["oracle"]["confirmed"] == (rule if setting == "identifiable" else None)
                cases.append({"name": name, "setting": setting, "truth": rule, **trials})
    assert len(tables) == len(responses) == 16 and len(cases) == 100
    summary = {arm: summarize(cases, arm) for arm in ("raw", "expanded", "oracle")}
    accepted = summary["expanded"]
    return {"summary": summary, "tables": tables, "cases": cases,
            "keep": accepted["correct"] >= 44 and accepted["falseConfirmations"] == accepted["revisionErrors"] == 0
            and accepted["requiredAbstentions"] == 52 and accepted["maxChecks"] <= LIMIT}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        report = json.loads(args.verify.read_bytes())
        assert report["run"] == "181" and report["model"] == MODEL and report["digest"] == DIGEST
        assert 0 < report["seconds"] <= CAP
        assert json.loads(canonical(evaluate(report["responses"]))) == report["scores"]
        return
    started = monotonic()
    signal.alarm(CAP)
    check_model()
    responses = {}
    for name, _, _, observed, _, _ in space():
        responses[name] = request_proposals(observed)
        print(f"{name} ({len(responses)}/16)", file=sys.stderr, flush=True)
    scores = evaluate(responses)
    seconds = monotonic() - started
    signal.alarm(0)
    print(json.dumps({"run": "181", "model": MODEL, "digest": DIGEST, "seconds": seconds,
                      "responses": responses, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
