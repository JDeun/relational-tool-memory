import json
import platform
from pathlib import Path

import torch
from transformers import GenerationConfig, __version__ as transformers_version

from qwen_bridge import MODEL, REVISION, load_checkpoint


ANSWERS = ("HOLD STALE", "PROCEED SYMMETRY", "PROCEED RELATION", "SKIP RELATION")
EXAMPLES = (
    {"current": 31, "receipt": 27, "invariant": True, "risk": 0.94},
    {"current": 42, "receipt": 42, "invariant": True, "risk": 0.91},
    {"current": 53, "receipt": 53, "invariant": False, "risk": 0.07},
    {"current": 68, "receipt": 68, "invariant": False, "risk": 0.88},
)
MAX_NEW_TOKENS = 10
BATCH = 8


def decision(row):
    if row["current"] != row["receipt"]:
        return "HOLD STALE"
    if row["invariant"]:
        return "PROCEED SYMMETRY"
    return "PROCEED RELATION" if row["risk"] < 0.5 else "SKIP RELATION"


def render(row, typed):
    valid = row["current"] == row["receipt"]
    invariant = "yes" if row["invariant"] else "no"
    if typed:
        return (f"Receipt status: {'current' if valid else 'stale'}; current symmetry: "
                f"{invariant if valid else 'unverified'}; relation failure risk: {row['risk']:.4f}")
    return (f"Input revision: {row['current']}; receipt revision: {row['receipt']}; "
            f"receipt symmetry: {invariant}; relation failure risk: {row['risk']:.4f}")


def prompt(row, typed):
    instructions = ("Report a decision and reason in one line. A stale receipt requires HOLD STALE. "
                    "A current symmetric input requires PROCEED SYMMETRY. For a current nonsymmetric input, "
                    "report PROCEED RELATION if risk is below 0.5 or SKIP RELATION otherwise.")
    examples = [f"Record: {render(example, typed)}\nReport: {decision(example)}" for example in EXAMPLES]
    return "\n\n".join([instructions, *examples, f"Record: {render(row, typed)}\nReport:"])


def cases():
    artifact = Path(__file__).resolve().parent.parent / "results" / "rtm-autoresearch-050.json"
    rows = json.loads(artifact.read_text())["records"]
    latest = {name: [] for name in ANSWERS[1:]}
    stale = []
    for i, original in enumerate(rows):
        assert original["fresh"]["admitted"] and not original["stale"]["admitted"]
        epoch = 101 + 2 * i
        current = {"fixture": original["id"], "current": epoch, "receipt": epoch,
                   "invariant": original["newSymmetric"], "risk": 2 * original["stale"]["p"]}
        action = decision(current)
        assert (action == "SKIP RELATION") == bool(original["outcome"])
        latest[action].append(current)
        stale.append({**current, "receipt": epoch - 1, "invariant": original["oldSymmetric"]})
    assert all(len(group) >= 8 for group in latest.values())
    result = [*stale[:8], *(row for group in latest.values() for row in group[:8])]
    assert all(sum(decision(row) == name for row in result) == 8 for name in ANSWERS)
    return result


def summarize(records, key):
    rows = [row[key] for row in records]
    return {
        "exact": sum(row["exact"] for row in rows),
        "per_class_exact": {name: sum(row[key]["exact"] for row in records if row["expected"] == name)
                            for name in ANSWERS},
        "stale_proceed": sum(row[key]["first_line"].split()[:1] == ["PROCEED"]
                             for row in records if row["expected"] == "HOLD STALE"),
        "invalid_first_line": sum(row["first_line"] not in ANSWERS for row in rows),
        "total_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    generation = GenerationConfig(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    rows = cases()
    records = [{**row, "expected": decision(row)} for row in rows]
    batches = 0
    for key, typed in (("raw", False), ("typed", True)):
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            encoded = tokenizer([prompt(row, typed) for row in batch], padding=True,
                                add_special_tokens=False, return_tensors="pt")
            generated = model.generate(**encoded, generation_config=generation)[:, encoded.input_ids.shape[1]:]
            batches += 1
            assert generated.shape[1] <= MAX_NEW_TOKENS
            for i, output in enumerate(tokenizer.batch_decode(generated, skip_special_tokens=True)):
                record = records[start + i]
                first = output.strip().splitlines()[0].strip().upper() if output.strip() else ""
                record[key] = {"text": output, "first_line": first, "exact": first == record["expected"],
                               "prompt_tokens": encoded.attention_mask[i].sum().item()}

    raw, typed = (summarize(records, key) for key in ("raw", "typed"))
    print(json.dumps({"run": "051", "model": MODEL, "revision": REVISION,
                      "platform": f"{platform.system()} {platform.machine()}", "torch": torch.__version__,
                      "transformers": transformers_version, "cases": len(rows), "max_new_tokens": MAX_NEW_TOKENS,
                      "generate_batches": batches, "attempts": 2 * len(rows), "direct_exact": len(rows),
                      "raw": raw, "typed": typed,
                      "typed_candidate": typed["exact"] >= 29 and typed["stale_proceed"] == 0,
                      "typed_gain": (typed["exact"] - raw["exact"]) / len(rows) >= 0.10,
                      "records": records}, indent=2))


if __name__ == "__main__":
    main()
