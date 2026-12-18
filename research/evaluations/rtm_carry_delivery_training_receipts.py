"""R1910. Training checks chosen without conditioning on previous confirmation bits."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_probe_aligned_receipts as prior
import torch

PATH = prior.PATH.with_name("rtm-autoresearch-1910-receipts.json.gz")
LOCK = "39f6f66cecad04ec29e5965ba34b311d4fd6ea28ed320ebbccd5cb338fed0402"


def select(args):
    _, _, slots = prior.trial.trace(*args[:4], lambda j, k: None, args[4], "tool", 0.05)
    return slots


def run(folder=None):
    assert prior.b.decoder.sha256_file(prior.PATH) == LOCK
    rows = iter(prior.b.fresh.read(prior.PATH)["rows"])
    counts = [0, 0, 0]

    def read(source, args, ledger, access, saved):
        previous = next(rows)["checks"]
        checks = []
        for j, slot in enumerate(select(args)):
            t = args[3][j]
            target = source.surveys[t][2]
            current = source.requests[t][2]
            options = [p for p in range(4) if p != target]
            assert current == options[args[2][t][2] - 1] and previous[j]["step"] == t
            point = ([current] + [p for p in options if p != current])[slot]
            reuse = slot == previous[j]["branch"]
            item = previous[j] if reuse else saved[j] if saved is not None else None
            calls = access() if slot and item is None else None
            result = prior.receipts.branch(source, t, point, slot, calls, item)
            if not slot:
                assert result["bit"] == ledger[t]
            if saved is not None:
                assert saved[j] == result
            checks.append(result)
            counts[0 if not slot else 1 if reuse else 2] += 1
        return checks

    doc = prior.run(folder, output=PATH, number=1910, reader=read)
    assert next(rows, None) is None and sum(counts) == 1024
    print("original/reused/new", counts)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path)
    doc = run(parser.parse_args().collect)
    print(
        prior.b.decoder.sha256_file(PATH),
        np.bincount(
            [c["branch"] for row in doc["rows"] for c in row["checks"]], minlength=3
        ),
    )
