"""Blind archive producer. Aggregate scoring is a separate command."""

import hashlib
import json
import re
import sys

import torch
from rtm_direction497 import read_one, train
from rtm_parser_cases497 import cases, count
from rtm_probe497 import TESTS, ledger, matrix, run_policy
from rtm_qwen3_stream import DIGEST, forward, load


def direct(prompt):
    # Resolve only public syntax, never a live backend. No hidden option or case metadata.
    request, line, answers, _ = prompt.splitlines()
    (tool,) = re.findall("csv|shlex", request)
    (target,) = re.findall(r"\d+", request)
    rev = answers.split()[1] in ("No", "아니요")
    return [1 if (count(tool, s, line) == int(target)) != rev else -1 for s in range(4)]


GENERAL = (
    "Which is larger? A. 6  B. 2",
    "Which one is a color? A. chair  B. blue",
    "Which animal can fly? A. horse  B. eagle",
    "Choose the sum of 1 and 3. A. 4  B. 8",
    "더 큰 수는 어느 쪽인가요? A. 3  B. 7",
    "과일을 고르세요. A. 사과  B. 모자",
    "바다에 사는 동물은? A. 고래  B. 토끼",
    "2에 5를 더하면? A. 6  B. 7",
)


def run(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(492201001)
    support = list(cases(0))
    held = [row for split in (1, 2) for row in cases(split)]
    assert len(support) == 48 and len(held) == 96
    assert len({r["line"] for r in support + held}) == 36
    assert not set(TESTS) & {r["line"] for r in held}
    texts = [r["prompt"] for r in support + held] + list(GENERAL)
    assert len(set(texts)) == len(texts)
    model = load(tag)
    # No across-prompt conditioning. Right padding follows the selected token.
    h, layer, proj, norm, lengths = forward(model, texts, batch=4)
    decoder = layer, proj, norm
    y = torch.tensor([direct(row["prompt"]) for row in support], dtype=torch.float32)
    fit = train(h[:48], texts[:48], y, decoder)

    def evaluate(i):
        return read_one(h[i], texts[i], fit, decoder)

    general = [evaluate(i) for i in range(144, len(texts))]
    rows = []
    for i, item in enumerate(held, 48):
        scores = evaluate(i)
        scores["direct"] = direct(texts[i])
        records = {k: run_policy(item["tool"], v) for k, v in scores.items()}
        rows.append({"id": item["id"], "scores": scores, "records": records})
    return {
        "tag": tag,
        "model": DIGEST[tag],
        "tokens": lengths,
        "ledger": {t: ledger(t) for t in ("csv", "shlex")},
        "matrix": {t: matrix(t) for t in ("csv", "shlex")},
        "vector_sha": hashlib.sha256(
            fit["v"].contiguous().numpy().tobytes()
        ).hexdigest(),
        "train": [evaluate(i) for i in range(48)],
        "general": general,
        "cases": support + held,
        "rows": rows,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            run(sys.argv[1]),
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
