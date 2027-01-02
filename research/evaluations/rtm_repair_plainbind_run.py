"""R7031/32. Bind evidence at unmarked description and request endings."""

import sys
from pathlib import Path
from unittest.mock import patch

import rtm_repair_glass_run as base
import torch
from rtm_repair_relay_spans import _offsets


def positions(tok, prompts, tokens):
    result = []
    for value, ids in zip(prompts, tokens, strict=True):
        text = str(value)
        lines = text.split("\n")
        if (
            len(lines) != 5
            or base.parent.PLACE in text
            or not lines[0].startswith("A. ")
            or not lines[1].startswith("B. ")
            or not lines[2].startswith(("Request: ", "요청: "))
            or any(not s or s != s.rstrip() for s in lines)
        ):
            raise ValueError("Expected two plain descriptions and a request")
        offsets = _offsets(tok, text, ids)
        row = []
        start = 0
        for line in lines[:3]:
            end = start + len(line)
            found = [i for i, (a, b) in enumerate(offsets) if a < end <= b]
            # A tokenizer may join the final punctuation and the newline.
            if len(found) != 1 or offsets[found[0]][1] > end + 1:
                raise ValueError("Ambiguous line ending")
            row.append(found[0])
            start = end + 1
        if not row[0] < row[1] < row[2] < len(ids) - 1:
            raise ValueError("Expected ordered sites before the answer")
        result.append(row)
    return torch.tensor(result, dtype=torch.long)


def run(name, path, root, out, device="cuda", *, source=None):
    if source is None:
        import rtm_repair_plainbind_data as source

    with patch.object(base.runner.source, "positions", positions):
        base.run(
            name,
            path,
            root,
            out,
            device,
            source=source,
            start=7030,
            physical="shared",
            modes=("shared", "blank"),
            panels=1,
        )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
