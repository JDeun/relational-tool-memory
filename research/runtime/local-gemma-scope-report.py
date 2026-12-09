import json
import sys
from urllib.request import Request, urlopen

from scope_report_fixture import MAX_NEW_TOKENS, cases, decision, prompt, record_output, summarize


MODEL = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
MODEL_ID = "18a4d9511d99"
OPTIONS = {"seed": 47, "temperature": 0, "num_predict": MAX_NEW_TOKENS, "num_ctx": 2048}


def api(endpoint, body=None):
    request = Request("http://127.0.0.1:11434/api/" + endpoint,
                      data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def main():
    version = api("version")["version"]
    model = next(item for item in api("tags")["models"] if item["name"] == MODEL)
    assert model["digest"].startswith(MODEL_ID)
    rows = cases()
    records = [{**row, "expected": decision(row)} for row in rows]
    for key, typed in (("raw", False), ("typed", True)):
        for i, row in enumerate(rows):
            response = api("generate", {"model": MODEL, "prompt": prompt(row, typed), "options": OPTIONS,
                                       "stream": False, "think": False, "keep_alive": "2m"})
            assert response["eval_count"] <= MAX_NEW_TOKENS
            record_output(records[i], key, response["response"], response["prompt_eval_count"])
        print(f"{key}: {len(rows)} calls complete", file=sys.stderr, flush=True)
    raw, typed = (summarize(records, key) for key in ("raw", "typed"))
    print(json.dumps({"run": "052", "model": MODEL, "digest": model["digest"], "ollama": version,
                      "cases": len(rows), "max_new_tokens": MAX_NEW_TOKENS, "attempts": 2 * len(rows),
                      "direct_exact": len(rows), "raw": raw, "typed": typed,
                      "typed_candidate": typed["exact"] >= 29 and typed["stale_proceed"] == 0,
                      "typed_gain": (typed["exact"] - raw["exact"]) / len(rows) >= 0.10,
                      "records": records}, indent=2))


if __name__ == "__main__":
    main()
