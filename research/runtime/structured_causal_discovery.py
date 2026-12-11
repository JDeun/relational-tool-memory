import argparse
from itertools import combinations, product
import json
from pathlib import Path
import signal
from time import monotonic
from urllib.request import Request, urlopen

from archive_triple_forecast import TOOLS, canonical
from causal_probe_pilot import digest_probe


MODEL = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
DIGEST = "18a4d9511d9965d973356e62310a2793771c22456be408cc06a05f04a6376acd"
CAP = 600
FIELDS = ("alpha", "beta", "gamma", "delta", "epsilon")
OPS = ("and", "or", "xor")
RULES = [("one", (i,)) for i in range(5)] + [(op, pair) for op in OPS for pair in combinations(range(5), 2)]
SCHEMA = {
    "type": "object", "required": ["hypotheses"], "additionalProperties": False,
    "properties": {"hypotheses": {"type": "array", "maxItems": 4, "items": {
        "type": "object", "required": ["op", "fields"], "additionalProperties": False,
        "properties": {"op": {"enum": ["one", *OPS]},
                       "fields": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"enum": list(FIELDS)}}},
    }}},
}


def predict(rule, bits):
    op, indices = rule
    if op == "one":
        return bits[indices[0]]
    a, b = (bits[i] for i in indices)
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    assert op == "xor"
    return a ^ b


def read(tool, truth, bits):
    if truth[0] == "parity3":
        return digest_probe(tool, bits, lambda fields: sum(fields[i] for i in truth[1]) % 2)
    return digest_probe(tool, bits, lambda fields: predict(truth, fields))


def space():
    for tool, op, shift in product(TOOLS, (*OPS, "parity3"), range(2)):
        a, b, c, d, noise = tuple(range(shift, 5)) + tuple(range(shift))
        inputs = sorted(tuple({a: left, b: repeated, c: repeated, d: repeated, noise: other}[i] for i in range(5))
                        for left, repeated, other in product((0, 1), repeat=3))
        truths = ([(op, tuple(sorted((a, b, noise))))] if op == "parity3"
                  else [(op, tuple(sorted((a, i)))) for i in (b, c, d)])
        observed = [(bits, read(tool, truths[0], bits)) for bits in inputs]
        assert all(read(tool, rule, bits) == value for rule in truths for bits, value in observed)
        fits = [rule for rule in RULES if compatible(rule, observed)]
        expected = sorted(truths) if op != "parity3" else []
        assert fits == expected
        yield f"{tool}/{op}/{shift}", tool, truths, observed, (a, noise)


def compatible(rule, evidence):
    return all(predict(rule, bits) == failure for bits, failure in evidence)


def parse_proposals(content):
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict) or not isinstance(parsed.get("hypotheses"), list) or len(parsed["hypotheses"]) > 4:
        return []
    proposals = set()
    for item in parsed["hypotheses"]:
        if not isinstance(item, dict) or not isinstance(item.get("fields"), list):
            continue
        if not all(field in FIELDS for field in item["fields"]):
            continue
        rule = (item.get("op"), tuple(sorted(FIELDS.index(field) for field in item["fields"])))
        if rule in RULES:
            proposals.add(rule)
    return sorted(proposals)


def choose_probe(candidates, observed, allowed, *, prior=None):
    best, rank = None, (0, 0)
    for base, _ in observed:
        for flip in allowed:
            intervention = tuple(1 - bit if i == flip else bit for i, bit in enumerate(base))
            outcomes = [predict(rule, intervention) for rule in candidates]
            positive = sum(outcomes)
            negative = len(candidates) - positive
            separation = min(positive, negative)
            if separation == 0:
                continue
            preference = 0
            if prior is not None:
                preference = sum(prior[rule] for rule, value in zip(candidates, outcomes, strict=True)
                                 if (value and positive == 1) or (not value and negative == 1))
            if (separation, preference) > rank:
                best, rank = (base, flip, intervention), (separation, preference)
    return best


def trial(tool, truth, candidates, observed, allowed, *, observer=read, limit=2):
    survivors = candidates.copy()
    evidence = []
    for _ in range(limit):
        test = choose_probe(survivors, observed, allowed)
        if test is None:
            break
        base, flip, bits = test
        value = observer(tool, truth, bits)
        evidence.append({"base": base, "field": flip, "input": bits, "failure": value})
        survivors = [rule for rule in survivors if predict(rule, bits) == value]
        if len(survivors) <= 1:
            break
    decided = survivors[0] if len(survivors) == 1 and evidence else None
    revision = None
    if evidence:
        inputs, wrong = evidence[-1]["input"], 1 - evidence[-1]["failure"]
        earlier = [(row["input"], row["failure"]) for row in evidence[:-1]]
        corrupted = [rule for rule in candidates if compatible(rule, [*earlier, (inputs, wrong)])]
        reread = observer(tool, truth, inputs)
        restored = [rule for rule in candidates if compatible(rule, [*earlier, (inputs, reread)])]
        revision = {"misrecorded": wrong, "reread": reread, "misrecordedSurvivors": corrupted,
                    "restoredSurvivors": restored, "exact": restored == survivors and reread == evidence[-1]["failure"]}
    return {"confirmed": decided, "remaining": survivors, "probes": evidence, "revision": revision}


def prompt(observed):
    table = "\n".join(" ".join(map(str, (*bits, error))) for bits, error in observed)
    return ("Find all Boolean formulas from the allowed grammar that match every row, including distinct formulas that "
            "fit equally well. 1 in the failure column means the formula is true. Allowed: one field unchanged (one), "
            "or two different fields joined by and, or, xor. Return hypotheses as JSON with op and fields, using an "
            "empty list if none match. Do not choose a single winner just because two fields behave identically.\n"
            f"{' '.join(FIELDS)} failure\n{table}\nJSON schema: {json.dumps(SCHEMA)}")


def evaluate(responses):
    cases, tables = [], []
    for name, tool, truths, observed, blocked in space():
        fits = sorted(rule for rule in RULES if compatible(rule, observed))
        proposals = parse_proposals(responses[name])
        candidates = [rule for rule in proposals if compatible(rule, observed)]
        tables.append({"name": name, "observed": observed, "modelCandidates": candidates, "oracleCandidates": fits})
        for rule in truths:
            settings = ("unknown",) if rule[0] == "parity3" else ("identifiable", "blocked")
            for setting in settings:
                allowed = range(5) if setting != "blocked" else blocked
                result = trial(tool, rule, candidates, observed, allowed)
                control = trial(tool, rule, fits, observed, allowed)
                expected = rule if setting == "identifiable" else None
                assert control["confirmed"] == expected
                cases.append({"name": name, "setting": setting, "truth": rule, **result})
    assert len(tables) == 16 and len(cases) == 76 and len(responses) == 16
    correct = sum(row["setting"] == "identifiable" and row["confirmed"] == row["truth"] for row in cases)
    false = sum(row["confirmed"] is not None and (row["setting"] != "identifiable" or row["confirmed"] != row["truth"]) for row in cases)
    abstained = sum(row["setting"] != "identifiable" and row["confirmed"] is None for row in cases)
    errors = sum(row["revision"] is not None and not row["revision"]["exact"] for row in cases)
    longest = max(len(row["probes"]) for row in cases)
    return {"correct": correct, "falseConfirmations": false, "requiredAbstentions": abstained,
            "revisionErrors": errors, "maxChecks": longest, "tableOracle": 36, "observationOnlyExpected": 12,
            "completeCandidateTables": sum(row["modelCandidates"] == row["oracleCandidates"]
                                           for row in tables if row["oracleCandidates"]),
            "keep": correct >= 33 and false == errors == 0 and abstained == 40, "tables": tables, "cases": cases}


def api(path, data=None):
    request = Request(f"http://127.0.0.1:11434/api/{path}", data=None if data is None else canonical(data),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def check_model():
    assert next(item["digest"] for item in api("tags")["models"] if item["name"] == MODEL) == DIGEST


def request_proposals(observed):
    reply = api("chat", {"model": MODEL, "messages": [{"role": "user", "content": prompt(observed)}],
                         "stream": False, "think": False, "format": SCHEMA,
                         "options": {"temperature": 0, "seed": 180, "num_ctx": 2048, "num_predict": 256}})
    return reply["message"]["content"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        report = json.loads(args.verify.read_bytes())
        assert report["run"] == "180" and report["digest"] == DIGEST and 0 < report["seconds"] <= CAP
        assert json.loads(canonical(evaluate(report["responses"]))) == report["scores"]
        return
    started = monotonic()
    signal.alarm(CAP)
    check_model()
    responses = {name: request_proposals(observed) for name, _, _, observed, _ in space()}
    scores = evaluate(responses)
    seconds = monotonic() - started
    signal.alarm(0)
    print(json.dumps({"run": "180", "model": MODEL, "digest": DIGEST, "seconds": seconds,
                      "responses": responses, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
