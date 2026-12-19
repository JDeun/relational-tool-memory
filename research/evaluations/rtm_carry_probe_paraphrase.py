"""R1901. Exchange a single verb at a fixed token index with frozen RTM matrices."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_probe_prefix as prior
import torch

context = prior.prior
study = prior.study
base = prior.base
LOCK = "becd9f70dfe545a36ab0c1d467d9fb4767eedcf5c4cbc1362d342864c62291df"
PATH = prior.PATH.with_name("rtm-autoresearch-1901-paraphrase.npz")
TIMES = PATH.with_name("rtm-autoresearch-1901-times.json")
FRAMES = ("front", "back")
KINDS = ("internal", "mixed")
ROUTES = ("same", "reverse", "neutral")
VERBS = ("decreases", "preserves", "increases")
PROMPTS = tuple(
    tuple(
        s.replace(old, new)
        for s, old, new in zip(
            group, ("weakens", "maintains", "strengthens"), VERBS, strict=True
        )
    )
    for group in (prior.PROMPTS, context.PROMPTS)
)


def check_tokens(tokens, positions):
    assert tokens.shape == (2, 3, 33)
    np.testing.assert_array_equal(positions, np.array([[[12, 16]] * 3, [[3, 7]] * 3]))
    for j, seq in enumerate(tokens):
        change = np.flatnonzero((seq != seq[:1]).any(0))
        assert len(change) == 1 and len(set(seq[:, change[0]])) == 3
        assert (
            change[0] < positions[j, 0, 0] if j == 0 else change[0] > positions[j, 0, 1]
        )


def selections(values, directions):
    assert (
        directions.shape == values.shape[-2:] and np.isin(directions, (-1, 0, 1)).all()
    )
    assert values.shape[:3] == (2, 2, 3)
    index = np.stack([directions + 1, 1 - directions, np.ones_like(directions)])
    rows = np.take_along_axis(values, index[None, None], axis=2)
    return {
        f"{f}_{k}_{r}": rows[i, j, h]
        for i, f in enumerate(FRAMES)
        for j, k in enumerate(KINDS)
        for h, r in enumerate(ROUTES)
    }


def validate(doc, old):
    assert str(doc["prior"]) == LOCK
    assert tuple(doc["names"]) == tuple(selections(doc["all"], doc["heldContext"]))
    np.testing.assert_array_equal(doc["prompts"], PROMPTS)
    np.testing.assert_array_equal(doc["weights"], old["weights"][0])
    for k in ("heldContext", "lag", "ordinary", "checkNames"):
        np.testing.assert_array_equal(doc[k], old[k])
    check_tokens(doc["tokens"], doc["positions"])
    assert doc["checks"].shape == (2, 3, 6) and np.max(abs(doc["checks"])) < 1e-8
    a = doc["all"]
    assert a.shape == (2, 2, 3, 2, 15746) and 0 <= a.min() <= a.max() <= 1
    for v in a:
        for p in v:
            assert np.max(abs(p[0] - p[2])) > 1e-12


@torch.no_grad()
def collect(reader, a, b, w):
    values = np.empty((2, 3, 2, 15746))
    times = {}
    for i, kind in enumerate(KINDS):
        start = perf_counter()
        for j, r in enumerate(reader.readers):
            s = torch.cat([r.score(study.write(t, w), kind) for t in a.split(256)])
            values[i, j] = study.predict(b, s).reshape(2, -1).numpy()
        times[kind] = perf_counter() - start
        print(kind, times[kind], flush=True)
    return values, times


def prepare(path):
    assert study.sha(prior.PATH) == LOCK
    hx, hb, lag = study.held()
    a = context.prior.previous.checked(hx).reshape(-1, 2, 8)
    b = hb.reshape(-1, 3, 2)
    with np.load(prior.PATH, allow_pickle=False) as old:
        assert old["names"][0] == "internal"
        w = torch.from_numpy(old["weights"][0])
        np.testing.assert_array_equal(old["heldContext"], context.direction(hx).numpy())
    start = perf_counter()
    model = base.attention.qwen.Frozen(path)
    before = model.ordinary()
    times = {"load": perf_counter() - start}
    tokens = np.array(
        [
            [
                model.tokenizer(s, return_tensors="pt").input_ids[0].tolist()
                for s in group
            ]
            for group in PROMPTS
        ]
    )
    positions = []
    all_values = []
    checks = []
    for frame, prompts in zip(FRAMES, PROMPTS, strict=True):
        start = perf_counter()
        with patch.object(base.attention.qwen, "Frozen", return_value=model):
            reader = context.Reader(path, prompts)
        times[frame + "_build"] = perf_counter() - start
        positions.append(reader.positions)
        print(frame, reader.positions, flush=True)
        keys, check = reader.audit(a, b, w)
        checks.append(check)
        values, times[frame] = collect(reader, a, b, w)
        all_values.append(values)
        del reader
    assert torch.equal(before, model.ordinary())
    assert all(v.grad is None for v in model.model.parameters())
    values = np.stack(all_values)
    directions = context.direction(hx).numpy()
    doc = {
        "prior": np.array(LOCK),
        "weights": w.numpy(),
        "tokens": tokens,
        "positions": np.asarray(positions),
        "prompts": np.array(PROMPTS),
        "lag": lag,
        "heldContext": directions,
        "ordinary": np.array([len(before), 0]),
        "checks": np.stack(checks),
        "checkNames": np.array(keys),
        "all": values,
        "names": np.array(list(selections(values, directions))),
    }
    with np.load(prior.PATH, allow_pickle=False) as old:
        validate(doc, old)
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(study.sha(PATH), doc["checks"])
