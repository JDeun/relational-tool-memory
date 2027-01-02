"""R2246. Replay three weight sets on identical fresh review outcomes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_explore_fit as fit
import rtm_carry_online_current_explore_inputs as data
import torch

base = fit.base
model = base.model
age = fit.data.age
PATH = data.PATH.with_name("rtm-autoresearch-2246-explore-read.npz")
TIME = PATH.with_suffix(".json")
FILES = (fit.WEIGHTS, age.WEIGHTS, base.WEIGHTS)
LOCKS = (
    "5503de4ede9d8f36a0cafb76d11e7a8d646fcd8d27ad504a34de9dd6892fc40f",
    "c3e6b25ff89e7b0059aa0c2e6ce7c72a6d889675c2858f6c0b7630fc844c01f3",
    "e50b2f9a4184e1cafbe4812fb78ae990616e20a2f7dc54116ace06e4cbf31c67",
)
ARMS = (
    ("internal", "relationOff", "rotate", "direct", "mlp"),
    ("internal", "direct", "mlp"),
    ("mlp",),
)
NAMES = (
    "internal",
    "relationOff",
    "rotate",
    "direct",
    "mlp",
    "originalInternal",
    "originalDirect",
    "originalMLP",
    "arrivalMLP",
)


def weights():
    out = []
    for i, (path, lock) in enumerate(zip(FILES, LOCKS, strict=True)):
        assert model.sha(path) == lock
        with np.load(path) as f:
            assert str(f["source"]) == data.scalar.LOCK
            assert tuple(f["names"]) == base.FIT
            assert str(f["prompt"]) == model.net.base.PROMPT
            assert float(f["scale"]) > 0
            np.testing.assert_array_equal(f["ids"], model.net.base.IDS)
            np.testing.assert_array_equal(f["schedule"], model.order().numpy())
            if i == 0:
                assert (
                    str(f["firstPass"])
                    == "489417574a7d3af8af882ac0dcb36d723fedcd2936b76bc91e44d3183b34d455"
                )
            out.append({k: f[k] for k in f.files})
    return out


def load(lock):
    assert model.sha(data.PATH) == lock
    with np.load(data.PATH) as f:
        doc = data.verify(f)
        doc.update(steps=f["steps"], flips=f["flips"])
    return doc


def pairs(doc):
    x, use = doc["x"], doc["use"]
    rows = age.pairs(x, use)
    original = base.pairs(x, use)
    torch.testing.assert_close(rows[:, 0], original[:, 0])
    return rows, rows, original


@torch.no_grad()
def run(path, lock):
    doc = load(lock)
    arrays = pairs(doc)
    learned = weights()
    start = perf_counter()
    with torch.enable_grad():
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    checks = []
    for i in (0, 1):
        assert reader.scale[False] == float(learned[i]["scale"])
        probe = arrays[i][torch.linspace(0, len(arrays[i]) - 1, 16).long()].flatten(
            0, 1
        )
        checks.append(
            model.audit(reader, probe, torch.from_numpy(learned[i]["internal"]))
        )
    times = {"setup": perf_counter() - start, "pairs": len(arrays[0]), "read": {}}
    results = []
    for arm, w, rows in zip(ARMS, learned, arrays, strict=True):
        for kind in arm:
            name = NAMES[len(results)]
            a = torch.from_numpy(w[kind if kind in base.FIT else "internal"])
            start = perf_counter()
            raw = torch.cat(
                [base.data.fit.scores(reader, b, kind, a) for b in rows.split(128)]
            )
            times["read"][name] = perf_counter() - start
            print(name, times["read"][name], len(raw), flush=True)
            assert torch.isfinite(raw).all()
            if kind == "relationOff":
                assert raw.abs().max() < 1e-10
            results.append(raw.numpy())
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    model.save(
        PATH,
        {
            "names": np.array(NAMES),
            "source": np.array(lock),
            "weights": np.array(LOCKS),
            "checks": np.array(checks),
            "ordinary": np.array([6, 0]),
            "raw": np.stack(results),
        },
    )
    if not TIME.exists():
        with TIME.open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
