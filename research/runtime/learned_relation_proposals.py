import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import signal
import sqlite3
from time import monotonic

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from archive_triple_forecast import canonical
from structured_causal_discovery import OPS, compatible, predict, trial


SEED = 182
LIMIT = 3
CAP = 180
DIGEST_ZERO = sha256(b"0").hexdigest()
TOOLS = ("json", "sqlite")


class ProposalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 4))

    def forward(self, evidence):
        swapped = evidence.reshape(-1, 2, 2, 2).transpose(1, 2).reshape(-1, 8)
        return (self.score(evidence) + self.score(swapped)) / 2

    @torch.inference_mode()
    def rank(self, observed):
        pairs, counts = features(observed)
        scores = self(counts).softmax(dim=-1)[:, 1:]
        ranked = [(float(scores[index, op_index]), op, pair)
                  for index, pair in enumerate(pairs) for op_index, op in enumerate(OPS)]
        return [(op, indices) for _, op, indices in sorted(ranked, reverse=True)]

    def propose(self, observed):
        return sorted(self.rank(observed)[:6])


def features(observed):
    pairs = list(combinations(range(len(observed[0][0])), 2))
    counts = []
    for left, right in pairs:
        row = [0] * 8
        for bits, outcome in observed:
            row[4 * bits[left] + 2 * bits[right] + outcome] += 1
        counts.append(row)
    return pairs, torch.tensor(counts, dtype=torch.float32) / len(observed)


def outcome(truth, bits):
    if truth[0] == "parity3":
        return sum(bits[index] for index in truth[1]) % 2
    return predict(truth, bits)


def observe(tool, truth, bits):
    if tool == "json":
        row = json.loads(canonical({"bits": bits, "digest": DIGEST_ZERO}))
        values, expected = row["bits"], row["digest"]
    else:
        assert tool == "sqlite"
        # One local scratch database per probe, discarded before returning.
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute("CREATE TABLE sample (bits TEXT, digest TEXT)")
            connection.execute("INSERT INTO sample VALUES (?, ?)", ("".join(map(str, bits)), DIGEST_ZERO))
            stored, expected = connection.execute("SELECT bits, digest FROM sample").fetchone()
            values = tuple(map(int, stored))
        finally:
            connection.close()
    return int(sha256(str(outcome(truth, values)).encode()).hexdigest() != expected)


def table(size, alias_count, op, rng, read):
    roles = list(range(size))
    rng.shuffle(roles)
    anchor, *sources = roles
    aliases, distractors = sources[:alias_count], sources[alias_count:]
    axis = {index: 1 for index in aliases}
    axis[anchor] = 0
    axis.update({index: position for position, index in enumerate(distractors, 2)})
    truths = ([(op, tuple(sorted((anchor, aliases[0], distractors[0]))))] if op == "parity3"
              else sorted((op, tuple(sorted((anchor, index)))) for index in aliases))
    rows = []
    for latent in product((0, 1), repeat=2 + len(distractors)):
        bits = tuple(latent[axis[index]] for index in range(size))
        rows.extend([(bits, read(truths[0], bits))] * rng.randint(1, 3))
    return sorted(rows), truths, (anchor, *distractors)


def fit():
    torch.manual_seed(SEED)
    rng = Random(SEED)
    head = ProposalHead()
    initial = parameters(head)
    inputs, labels = [], []
    for index in range(768):
        size = rng.choice((5, 6))
        op = (*OPS, "parity3")[index % 4]
        observed, _, _ = table(size, rng.randint(1, size - 2), op, rng, outcome)
        pairs, counts = features(observed)
        inputs.append(counts)
        for pair in pairs:
            fits = [i + 1 for i, candidate in enumerate(OPS) if compatible((candidate, pair), observed)]
            assert len(fits) <= 1
            labels.append(fits[0] if fits else 0)
    inputs, labels = torch.cat(inputs), torch.tensor(labels)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.003)
    weights = torch.tensor([0.25, 1, 1, 1])
    for _ in range(30):
        for selection in torch.randperm(len(inputs)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(head(inputs[selection]), labels[selection], weight=weights)
            loss.backward()
            optimizer.step()
    return {"initial": initial, "learned": parameters(head)}


def parameters(head):
    return {key: value.detach().tolist() for key, value in head.state_dict().items()}


def restored(weights):
    head = ProposalHead().eval()
    head.load_state_dict({key: torch.tensor(value, dtype=torch.float32) for key, value in weights.items()})
    return head


def consistent_hypotheses(observed):
    size = len(observed[0][0])
    rules = [("one", (i,)) for i in range(size)] + [(op, pair) for op in OPS for pair in combinations(range(size), 2)]
    return [rule for rule in rules if compatible(rule, observed)]


def holdout():
    for tool, op, episode in product(TOOLS, (*OPS, "parity3"), range(12)):
        name = f"{tool}/{op}/{episode}"
        rng = Random(f"rtm/182/held/{name}")
        observed, truths, blocked = table(7, 2 + episode % 3, op, rng,
                                          lambda rule, bits: observe(tool, rule, bits))
        fits = consistent_hypotheses(observed)
        assert fits == ([] if op == "parity3" else truths)
        yield name, tool, observed, truths, blocked, fits


def verify_candidates(tool, truth, observed, allowed, selected, full):
    result = trial(tool, truth, selected, observed, allowed, observer=observe, limit=LIMIT)
    if result["confirmed"] is not None:
        evidence = [(row["input"], row["failure"]) for row in result["probes"]]
        survivors = [candidate for candidate in full if compatible(candidate, evidence)]
        if survivors != [result["confirmed"]]:
            result["confirmed"] = None
    return result


def evaluate(weights):
    heads = {arm: restored(values) for arm, values in weights.items()}
    summaries = {arm: dict.fromkeys(("completeTables", "correct", "false", "abstained", "revised", "revisionErrors"), 0)
                 for arm in (*heads, "oracle")}
    ledger = []
    for name, tool, observed, truths, blocked, fits in holdout():
        candidates = {arm: [rule for rule in head.propose(observed) if rule in fits] for arm, head in heads.items()}
        candidates["oracle"] = fits
        decisions = []
        for arm, selected in candidates.items():
            metrics = summaries[arm]
            metrics["completeTables"] += bool(fits) and selected == fits
            for rule in truths:
                settings = ("unknown",) if not fits else ("available", "blocked")
                for setting in settings:
                    allowed = blocked if setting == "blocked" else range(7)
                    result = verify_candidates(tool, rule, observed, allowed, selected, fits)
                    confirmed = result["confirmed"]
                    if setting == "available":
                        metrics["correct"] += confirmed == rule
                    else:
                        metrics["abstained"] += confirmed is None
                    metrics["false"] += confirmed is not None and (confirmed != rule or setting != "available")
                    if result["revision"] is not None:
                        metrics["revised"] += 1
                        metrics["revisionErrors"] += not result["revision"]["exact"]
                    decisions.append([arm, setting, rule, confirmed, result["probes"], result["revision"]])
        ledger.append({"table": name, "candidates": candidates, "decisions": decisions})
    assert len(ledger) == 96
    assert summaries["oracle"] == {"completeTables": 72, "correct": 216, "false": 0, "abstained": 240,
                                   "revised": 216, "revisionErrors": 0}
    learned = summaries["learned"]
    return {"summaries": summaries, "keep": learned["correct"] >= 206 and learned["completeTables"] >= 69
            and learned["false"] == learned["revisionErrors"] == 0 and learned["abstained"] == 240,
            "ledger": ledger}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = monotonic()
    signal.alarm(CAP)
    if args.verify:
        report = json.loads(args.verify.read_bytes())
        assert report["run"] == "182" and 0 < report["seconds"] <= CAP
        assert json.loads(canonical(evaluate(report["weights"]))) == report["scores"]
    else:
        weights = fit()
        scores = evaluate(weights)
        print(canonical({"run": "182", "torch": torch.__version__, "seconds": monotonic() - started,
                         "weights": weights, "scores": scores}).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
