import json
import platform

import torch
from transformers import GenerationConfig, __version__ as transformers_version

from qwen_bridge import MODEL, REVISION, load_checkpoint
from scope_report_fixture import MAX_NEW_TOKENS, cases, decision, prompt, record_output, summarize


BATCH = 8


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
                record_output(records[start + i], key, output, encoded.attention_mask[i].sum().item())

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
