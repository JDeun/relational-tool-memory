import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import signal
from time import monotonic

import torch

from qwen_four_route_choice import ORDERS, fresh_cases
from qwen_route_fee_transfer import FEES, anchor_inputs, centers_for, fee_router, fees_for, inspect
from qwen_route_policy import dataset, train_bridge
from qwen_tie_anchors import DOMAIN as TRAIN_REFERENCE
from track_b_role_readout import RESEARCH
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/hidden-stage-revision/121"
ROUTES = ("Amber", "Cedar", "Linen", "Slate")
FEE_CODES = (*FEES["novel"], None)
FRACTIONS = ("no points", "one tenth of a point", "three tenths of a point", "half a point")
HEADER = "A successful run earns one point."
FOOTER = "The audit recorded 50 failed runs."
FORMS = (
    "Fee for route {name} per attempt is {points} points.",
    "Each try of route {name} incurs {percent}% of one point.",
    "For every attempt, charge route {name} {fraction}.",
    "Route {name} charges {milli} thousandths of a point every try.",
)
ROUTE_PATTERN = "(" + "|".join(ROUTES) + ")"
FEE_PATTERNS = {
    "points": r"(0\.[0-9]{3})", "percent": r"([0-9]{1,2})",
    "fraction": "(" + "|".join(FRACTIONS) + ")", "milli": r"([0-9]{1,3})",
}
PATTERNS = tuple(re.compile(re.escape(form).replace(r"\{name\}", ROUTE_PATTERN).replace(re.escape("{" + field + "}"), pattern))
                 for form, (field, pattern) in zip(FORMS, FEE_PATTERNS.items(), strict=True))
EXAMPLES = (
    ("A try of Jade is free.", "Jade", 0),
    ("Oak pays ten percent of one point each time it tries.", "Oak", 1),
    ("Reed owes 0.30 points regardless of outcome.", "Reed", 2),
    ("The fee for Moss is half a point even on failure.", "Moss", 3),
    ("Dune owes a fee only if it succeeds.", "Dune", 4),
)


def clause(name, value, kind):
    return FORMS[kind].format(name=name, points=f"{value / 1000:.3f}", percent=value // 10, milli=value,
                              fraction=FRACTIONS[FEE_CODES.index(value)])


def plans(cases):
    truth = fees_for("novel").tolist()
    out = []
    for env, split in enumerate(cases):
        for index, fees in enumerate(truth):
            order = ORDERS[(env + index) % len(ORDERS)]
            lines = [clause(name, fee, (env + index + i) % 4) for i, (name, fee) in enumerate(zip(ROUTES, fees, strict=True))]
            out.append({"split": split, "index": index, "kind": "explicit",
                        "text": "\n".join((HEADER, *(lines[j] for j in order), FOOTER)), "fees": fees})
    for env, split in enumerate(cases):
        for index, fees in enumerate(truth[:8]):
            ordinal = 8 * env + index
            route = ordinal % 4
            lines = [clause(name, fee, (env + index + i) % 4) for i, (name, fee) in enumerate(zip(ROUTES, fees, strict=True))]
            if ordinal < 8:
                kind = "missing"
                lines.pop(route)
            elif ordinal < 16:
                kind = "conflict"
                new_fee = FEE_CODES[(FEE_CODES.index(fees[route]) + 1) % 4]
                lines.append(clause(ROUTES[route], new_fee, 0))
            else:
                kind = "conditional"
                lines[route] = f"Route {ROUTES[route]} charges {fees[route] / 1000:.3f} points only if it succeeds."
            out.append({"split": split, "index": index, "kind": kind, "text": "\n".join((HEADER, *lines, FOOTER)), "fees": None})
    return out


def ground(text):
    found = {}
    for line in text.splitlines():
        if line in (HEADER, FOOTER):
            continue
        for i, pattern in enumerate(PATTERNS):
            if match := pattern.fullmatch(line):
                name, raw = match.groups()
                if i == 0:
                    value = int(raw[2:])
                elif i == 1:
                    value = 10 * int(raw)
                elif i == 2:
                    value = FEE_CODES[FRACTIONS.index(raw)]
                else:
                    value = int(raw)
                if name in found or value not in FEE_CODES[:-1]:
                    return None
                found[name] = value
                break
        else:
            return None
    return [found[route] for route in ROUTES] if len(found) == len(ROUTES) else None


def extraction_prompt(text, route):
    instruction = ("Read the message and identify the unconditional fee per attempt for the target route. "
                   "Ignore success reward and audit counts. Use code 0 for zero, 1 for 0.10 points, 2 for 0.30 points, "
                   "3 for 0.50 points, and 4 when a fee is missing, conflicting or payable only on success.")
    examples = "\n\n".join(f"Message: {line}\nTarget: {name}\nCode: {code}" for line, name, code in EXAMPLES)
    return f"{instruction}\n\n{examples}\n\nMessage:\n{text}\nTarget: {route}\nCode: "


def decode(codes):
    assert len(codes) == 4 and all(0 <= i < len(FEE_CODES) for i in codes)
    return None if 4 in codes else [FEE_CODES[i] for i in codes]


def measure(training, cases, tasks, anchors):
    from qwen_bridge import MODEL, REVISION, QwenBridge, load_checkpoint

    model, tokenizer = load_checkpoint()
    started = monotonic()
    signal.alarm(720)

    def tokens(text):
        return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    answers = [tokens(label).item() for label in (" A", " B")]
    code_ids = [tokens(str(i)).item() for i in range(5)]
    assert len(set(code_ids)) == 5
    bridge = QwenBridge()
    fit = train_bridge(bridge, model, tokens, answers, training)
    forwards = 0

    def reserve():
        nonlocal forwards
        forwards += 1
        assert forwards <= 900

    questions = [tokens(extraction_prompt(task["text"], route)).flatten() for task in tasks for route in ROUTES]
    codes = []
    for i in range(0, len(questions), 8):
        reserve()
        chunk = questions[i:i + 8]
        padded = torch.nn.utils.rnn.pad_sequence(chunk, batch_first=True, padding_value=tokenizer.pad_token_id, padding_side="left")
        lengths = torch.tensor([len(row) for row in chunk])
        mask = (torch.arange(padded.shape[1])[None, :] >= padded.shape[1] - lengths[:, None]).long()
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        with torch.no_grad():
            logits = model(padded, attention_mask=mask, position_ids=positions, logits_to_keep=1, use_cache=False).logits[:, -1]
            codes.extend(logits[:, code_ids].argmax(dim=1).tolist())
    extraction_forwards = forwards
    vector_codes = [codes[i:i + 4] for i in range(0, len(codes), 4)]
    raw, dispatch = fee_router(bridge, model, tokens, answers, anchors, reserve)
    routes = []
    for i, (task, proposed) in enumerate(zip(tasks, vector_codes, strict=True)):
        if task["kind"] != "explicit":
            continue
        values = (decode(proposed), ground(task["text"]))
        targets = sorted({tuple(vector) for vector in values if vector is not None})
        evidence = cases[task["split"]][0]["clean"][task["index"]].tolist()
        for vector in targets:
            routes.append({"task": i, "fees": list(vector), "result": dispatch(evidence, vector)})
    assert monotonic() - started < 720
    signal.alarm(0)
    return {"model": MODEL, "revision": REVISION, "torch": torch.__version__,
            "host": platform.platform(), "adapterFit": fit, "extractionCodes": vector_codes, "extractionForwards": extraction_forwards,
            "anchorOdds": raw, "routes": routes, "forwards": forwards}


def score(cases, tasks, anchors, record):
    centers = centers_for(anchors, record["anchorOdds"])
    extracted = {
        "qwen": [decode(value) for value in record["extractionCodes"]],
        "grammar": [ground(task["text"]) for task in tasks],
    }
    assert all(len(values) == len(tasks) for values in extracted.values())
    routed = {}
    for row in record["routes"]:
        i, fees = row["task"], row["fees"]
        task = tasks[i]
        assert task["kind"] == "explicit" and any(values[i] == fees for values in extracted.values())
        evidence = cases[task["split"]][0]["clean"][task["index"]].tolist()
        key = i, tuple(fees)
        assert key not in routed
        routed[key] = inspect(row["result"], evidence, fees, centers)
    assert record["extractionForwards"] == math.ceil(len(tasks) * 4 / 8)
    assert record["forwards"] == record["extractionForwards"] + len(anchors) + 3 * len(routed)
    arms = {}
    for method, values in extracted.items():
        fee_matches = route_matches = explicit_abstentions = 0
        invalid = {"missing": 0, "conflict": 0, "conditional": 0}
        for i, (task, fees) in enumerate(zip(tasks, values, strict=True)):
            if task["kind"] != "explicit":
                invalid[task["kind"]] += int(fees is not None)
                continue
            actual = task["fees"]
            fee_matches += int(fees == actual)
            if fees is None:
                explicit_abstentions += 1
                continue
            evidence = cases[task["split"]][0]["clean"][task["index"]]
            direct = (evidence - evidence.new_tensor(actual)).argmax().item()
            route_matches += int(routed[i, tuple(fees)] == direct)
        arms[method] = {"feeMatches": fee_matches, "routeMatches": route_matches, "explicitAbstentions": explicit_abstentions,
                        "invalidAccepted": invalid}
    checks = {"passesModel": arms["qwen"]["feeMatches"] >= 69 and arms["qwen"]["routeMatches"] >= 69
              and not any(arms["qwen"]["invalidAccepted"].values()),
              "passesGrammar": arms["grammar"]["feeMatches"] == 72 and arms["grammar"]["routeMatches"] >= 69
              and not any(arms["grammar"]["invalidAccepted"].values())}
    return {**checks, "explicit": 72, "ambiguous": 24, "arms": arms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training, _, _ = dataset(TRAIN_REFERENCE)
    cases, data = fresh_cases(DOMAIN, count=24)
    anchors = anchor_inputs()
    tasks = plans(cases)
    assert len(tasks) == 96 and sum(task["kind"] == "explicit" for task in tasks) == 72
    assert all(ground(task["text"]) == task["fees"] for task in tasks)
    data["textDigest"] = hashlib.sha256(json.dumps(tasks, separators=(",", ":")).encode()).hexdigest()
    reference = json.loads((RESEARCH / "results/rtm-autoresearch-120.json").read_text())
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert record["data"] == data
    else:
        record = {"run": "121", "data": data, **measure(training, cases, tasks, anchors)}
    assert record["adapterFit"] == reference["adapterFit"]
    verify_or_print({**record, "scores": score(cases, tasks, anchors, record)}, args.verify)
