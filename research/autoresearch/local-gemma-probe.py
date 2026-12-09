import gzip
import json
import random
import sys
import zlib
from collections import Counter
from statistics import mean
from urllib.request import Request, urlopen


MODEL = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
MODEL_ID = "18a4d9511d99"
SCOPES = ("sable", "cedar")
OPTIONS = {"seed": 47, "temperature": 0, "num_predict": 32, "num_ctx": 2048}


def api(endpoint, data=None):
    request = Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as body:
        return json.load(body)


def outcomes(scope, variant, level, fixture):
    first = (f"fixture {fixture}\n" * 12).encode()
    if scope == "sable":
        original = first
        stream = zlib.compress(first, level, wbits=variant)
    else:
        second = first[::-1]
        original = first + second
        member = gzip.compress(second, compresslevel=level, mtime=0)
        stream = gzip.compress(first, compresslevel=level, mtime=0) + (member if variant else member[:-6])

    def full(decode, *args):
        try:
            return int(decode(stream, *args) == original)
        except (zlib.error, EOFError, gzip.BadGzipFile):
            return 0

    return scope, full(zlib.decompress, 31), full(gzip.decompress)


def brier(probability, target):
    return 2 * (probability / 100 - target) ** 2


def main():
    version = api("version")["version"]
    model = next(item for item in api("tags")["models"] if item["name"] == MODEL)
    assert model["digest"].startswith(MODEL_ID), "installed model differs from the frozen build"
    training = [
        outcomes(scope, variant, level, f"train-{scope}-{level}-{index}")
        for scope, by_level in zip(SCOPES, (((-15, 15, 31), (-15, 15, 31)), ((0, 1, 1), (0, 0, 1))))
        for level, variants in zip((1, 9), by_level)
        for index, variant in enumerate(variants)
    ]
    random.Random(47).shuffle(training)
    counts = Counter(training)
    assert len(training) == 12 and counts["cedar", 0, 0] == counts["cedar", 0, 1] == 3
    rendered = {
        "rows": "scope trial target\n" + "\n".join(f"{scope} {trial} {target}" for scope, trial, target in training),
        "counts": "scope trial target_0_count target_1_count\n" + "\n".join(
            f"{scope} {trial} {counts[scope, trial, 0]} {counts[scope, trial, 1]}"
            for scope, trial in sorted({(scope, trial) for scope, trial, _ in training})
        ),
    }

    trials = [
        (f"{scope}-{index}", *outcomes(scope, variant, 6, f"test-{scope}-{index}"))
        for scope, variants in zip(SCOPES, ((-15, 15, 31, 31), (0, 1, 0, 1)))
        for index, variant in enumerate(variants)
    ]
    assert len(trials) == 8
    assert all(sum(target for _, group, _, target in trials if group == scope) == 2 for scope in SCOPES)
    records = []
    for case, scope, trial, target in trials:
        observations = [("corrected", trial)]
        if scope == "sable":
            observations.insert(0, ("incorrect_record", 1 - trial))
        for state, seen in observations:
            negatives, positives = counts[scope, seen, 0], counts[scope, seen, 1]
            assert negatives + positives > 0
            row = {"case": case, "scope": scope, "record": state, "trial": seen, "truth": target,
                   "direct_probability_percent": 100 * positives / (negatives + positives)}
            for name, evidence in rendered.items():
                prompt = (
                    "Estimate the chance that the target result is 1 for the query using the historical records. "
                    "Trial and target are different binary results. Condition on both the scope and trial result. "
                    "Return probability as an integer percentage from 0 to 100.\n\n"
                    f"History:\n{evidence}\n\nQuery: scope={scope}, trial={seen}."
                )
                result = api("generate", {
                    "model": MODEL, "prompt": prompt, "options": OPTIONS,
                    "stream": False, "think": False, "keep_alive": "2m",
                    "format": {"type": "object", "properties": {"probability": {
                        "type": "integer", "minimum": 0, "maximum": 100,
                    }}, "required": ["probability"], "additionalProperties": False},
                })
                try:
                    percent = json.loads(result["response"])["probability"]
                    if type(percent) is not int or not 0 <= percent <= 100:
                        raise ValueError("invalid percentage")
                    parsed = True
                except (ValueError, KeyError, TypeError):
                    percent, parsed = 50, False
                row[name] = {"percent": percent, "parsed": parsed, "response": result["response"],
                             "input_tokens": result["prompt_eval_count"], "output_tokens": result["eval_count"]}
            records.append(row)
            print(f"{len(records) * len(rendered)}/24 calls · {case} · {state}", file=sys.stderr, flush=True)

    def summary(rows):
        return {
            "cases": len(rows),
            "direct_brier": mean(brier(row["direct_probability_percent"], row["truth"]) for row in rows),
            **{name: {
                "brier": mean(brier(row[name]["percent"], row["truth"]) for row in rows),
                "input_tokens": sum(row[name]["input_tokens"] for row in rows),
                "invalid_responses": sum(not row[name]["parsed"] for row in rows),
            } for name in rendered},
        }

    clean = summary([row for row in records if row["record"] == "corrected"])
    single = summary([row for row in records if row["record"] == "corrected" and row["scope"] == "sable"])
    wrong = summary([row for row in records if row["record"] == "incorrect_record"])
    shifted = summary([row for row in records if row["scope"] == "cedar"])
    keep = (clean["counts"]["brier"] < clean["rows"]["brier"] + 0.02
            and 4 * clean["counts"]["input_tokens"] <= 3 * clean["rows"]["input_tokens"]
            and single["counts"]["brier"] < wrong["counts"]["brier"])
    assert len(records) * len(rendered) == 24
    assert all(row[name]["output_tokens"] <= OPTIONS["num_predict"] for row in records for name in rendered)
    print(json.dumps({
        "run": "038", "ollama": version, "model": MODEL, "digest": model["digest"], "options": OPTIONS,
        "training": training, "corrected_all": clean, "corrected_single": single,
        "incorrect_single": wrong, "joined_scope": shifted,
        "decision": "keep_text_readout" if keep else "discard_text_readout",
        "records": records,
    }, indent=2))


if __name__ == "__main__":
    main()
