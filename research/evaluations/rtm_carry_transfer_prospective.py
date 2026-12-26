"""R2072–2073. Freeze new delivery paths and reuse the registered 0.8B readouts."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_surrogate_frozen as small
import rtm_carry_transfer_panel as panel
import torch

features = small.features
model = small.model
PATH = panel.PATH.with_name("rtm-autoresearch-2072-transfer-input.npz")
FROZEN = PATH.with_name("rtm-autoresearch-2073-transfer-small.npz")
TIMES = PATH.with_name("rtm-autoresearch-2073-times.json")
SEED = 207201


def paths(n):
    j = np.arange(8)
    circle = (1 << j) | (1 << ((j + 1) % 8))
    return np.column_stack(
        (features.data.sample(n, SEED), np.broadcast_to(circle, (n, 8)))
    )


@contextmanager
def active():
    with (
        patch.object(features, "paths", paths),
        patch.object(features, "PATH", PATH),
        patch.object(small, "PATH", FROZEN),
        patch.object(model.base, "PROMPT", model.prompt.PROMPT),
        patch.object(model.base, "WORDS", model.prompt.WORDS),
        patch.object(model.base, "IDS", model.prompt.IDS),
    ):
        yield


def prepare(lock):
    assert small.sha(panel.PATH) == lock
    raw = panel.b.fresh.read(panel.PATH)
    assert raw["run"] == 2071 and raw["priorCount"] == 258304
    with patch.object(panel.prior, "fresh", panel.fresh):
        base, values = features.fresh.build(raw["entries"])
    doc = features.features(base, values, paths(256))
    doc["source"] = np.array(lock)
    with active():
        added, _, _ = features.audit(doc)
    print("valid, updated", np.count_nonzero(doc["slot"]), added.sum(), flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.checkpoint is None:
        torch.set_num_threads(1)
        features.fresh.save(PATH, prepare(args.lock))
    else:
        torch.set_num_threads(4)
        with active(), patch.object(small, "TIMES", TIMES):
            frozen, times = small.prepare(args.checkpoint, args.lock)
            features.fresh.save(FROZEN, frozen)
            if not TIMES.exists():
                with TIMES.open("x") as f:
                    small.json.dump(times, f, sort_keys=True, allow_nan=False)
            print(frozen["checks"])
