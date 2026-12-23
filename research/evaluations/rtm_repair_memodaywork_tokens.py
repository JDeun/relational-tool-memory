"""R8733. Replay both checkpoint tokenizers offline without loading model weights."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaywork_data as data
from rtm_repair_memodaystatus_data import cue
from rtm_repair_memodaysubject_swap import _exchange

HASH = (
    "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
    "9cad58a1ba9824a35574be51e8c9dcc2164a662cdfe56b1b008e06a231f80f0b",
)


def capture(root, out, qwen, gemma):
    import transformers

    public = data.io.load(root / data.measured.file(8726, "data").name, data.PINS[8726])
    lines = public["test"]
    prompts = [[cue(line), cue(_exchange(line))] for line in lines]
    views = []
    for path, digest in zip((qwen, gemma), HASH, strict=True):
        if data.io.sha(path / "tokenizer.json") != digest:
            raise ValueError("Unexpected tokenizer")
        tok = transformers.AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        views.append(
            [
                [len(tok(s, add_special_tokens=True).input_ids) for s in pair]
                for pair in prompts
            ]
        )
    dest = out / data.file(8733, "tokens").name
    data.io.save(
        dest,
        {
            "run": 8733,
            "registration": data.REG,
            "sources": [data.PINS[8726]],
            "transformers": transformers.__version__,
            "tokenizers": HASH,
            "layout": "Token counts, including special tokens, in Qwen then Gemma order. Original and subject-exchanged requests.",
        },
        {"lengths": np.asarray(views, dtype=np.int64)},
    )


if __name__ == "__main__":
    capture(*(Path(x) for x in sys.argv[1:]))
