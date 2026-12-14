"""A fixed instruction-tuned comparison for the frozen multilingual prompts."""

from hashlib import sha256
import json
import re
import signal
from time import monotonic

from rtm_multilingual_isolation import QUESTIONS
from structured_causal_discovery import DIGEST, MODEL, api, check_model


def main():
    signal.alarm(360)
    started = monotonic()
    check_model()
    records = {}
    for language, prompts in QUESTIONS.items():
        answers = []
        for prompt, truth in prompts:
            reply = api("chat", {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                                 "stream": False, "think": False, "keep_alive": "2m",
                                 "options": {"temperature": 0, "seed": 47, "num_ctx": 2048, "num_predict": 16}})
            assert reply["eval_count"] <= 16
            decoded = reply["message"]["content"]
            found = re.search(r"(?<!\d)\d{3}(?!\d)", decoded)
            answers.append({"expected": truth, "decoded": decoded, "correct": bool(found and int(found[0]) == truth)})
        records[language] = answers
    scores = {key: sum(row["correct"] for row in answers) for key, answers in records.items()}
    quality = sum(scores.values()) >= 13 and min(scores.values()) >= 3
    print(json.dumps({"run": 246, "seconds": monotonic() - started, "decision": "keep" if quality else "discard",
                      "model": MODEL, "digest": DIGEST, "ollama": api("version")["version"],
                      "fixtureSha256": sha256(json.dumps(QUESTIONS, ensure_ascii=False).encode()).hexdigest(),
                      "correct": sum(scores.values()), "total": 16, "byLanguage": scores,
                      "results": records}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
