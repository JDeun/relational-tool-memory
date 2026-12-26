"""R5814/15. Apply paired, retrieved memory at the frozen final feedforward input."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_memory as task
import torch
from safetensors import safe_open

INPUT = "c35fbb6ed629a46ccd22c3c7c642d7e1f1d39df9ffeed6702a3ad6084ac57f85"
RUN = {"qwen": 5814, "gemma": 5815}
FILES = {
    "qwen": (
        "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
        "model.safetensors-00001-of-00001.safetensors",
        "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
    ),
    "gemma": (
        "e5faef0dd1a8f2437f6010721146b85433eaa90e679ef011e803c7ffefae73b8",
        "model.safetensors",
        "76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57",
    ),
}


def layer(name, folder):
    config_hash, filename, sha = FILES[name]
    for f, digest in (("config.json", config_hash), (filename, sha)):
        with (folder / f).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {f}")
    info = json.loads((folder / "config.json").read_text())["text_config"]
    index = info["num_hidden_layers"] - 1
    if name == "qwen":
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5MLP,
            Qwen3_5TextConfig,
        )

        m = Qwen3_5MLP(Qwen3_5TextConfig.from_dict(info), info["intermediate_size"])
    else:
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextConfig,
            Gemma4TextMLP,
        )

        m = Gemma4TextMLP(Gemma4TextConfig.from_dict(info), index)
    prefix = f"model.language_model.layers.{index}.mlp."
    with safe_open(folder / filename, framework="pt", device="cpu") as f:
        keys = f.keys()
        weights = {
            k[len(prefix) :]: f.get_tensor(k) for k in keys if k.startswith(prefix)
        }
    m.load_state_dict(weights, strict=True)
    for k, w in m.state_dict().items():
        if not torch.equal(w, weights[k].float()):
            raise ValueError("Weights differ")
    return m.eval().requires_grad_(False).double(), prefix


def representations(x, e, r, f):
    together, episode, relation, zero = f
    interaction = (together - episode) - (relation - zero)
    return (
        interaction,
        together,
        episode,
        relation,
        zero,
        x,
        x + e + r,
        e * r,
        np.concatenate([x, e, r], axis=-1),
        np.concatenate([zero, episode, relation], axis=-1),
        np.zeros_like(interaction),
    )


@torch.no_grad()
def measure(m, x):
    e, r, n = task.memory(x)
    z = np.stack([x + e + r, x + e, x + r, x])
    batch = torch.from_numpy(z.reshape(-1, x.shape[-1]))
    out = m(batch)
    single = torch.cat([m(row[None]) for row in batch])
    error = float((out - single).abs().max())
    if not np.isfinite(error) or error > 1e-8:
        raise ArithmeticError("MLP batch replay failed")
    raw = out.numpy().reshape(z.shape)
    features = representations(x, e, r, raw)
    if len(features) != len(task.ARMS):
        raise ValueError("Missing comparison")
    scores, prob = map(np.stack, zip(*(task.ridge(f) for f in features), strict=True))
    return {
        "experience": e,
        "relation": r,
        "nearest": n,
        "corners": raw,
        "scores": scores,
        "prob": prob,
        "batchError": np.array(error),
    }


def run(name, model, data, out):
    torch.set_num_threads(4)
    x = task.io.load(data, INPUT)[name]
    dest = out / f"rtm-autoresearch-{RUN[name]}-failure-log-write-{name}.json"
    out.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    m, prefix = layer(name, model)
    before = [p._version for p in m.parameters()]
    start = perf_counter()
    clean = measure(m, x)
    ledger = x.copy()
    ledger[0] = x[1]
    damaged = measure(m, ledger)
    ledger[0] = x[0]
    recovered = measure(m, ledger)
    for key in clean:
        np.testing.assert_array_equal(clean[key], recovered[key])
    if before != [p._version for p in m.parameters()] or any(
        p.requires_grad for p in m.parameters()
    ):
        raise ValueError("Frozen MLP changed")
    for j in (0, 1):
        e, r = clean["experience"], clean["relation"]
        if j:
            e = np.zeros_like(e)
        else:
            r = np.zeros_like(r)
        with torch.no_grad():
            z = torch.from_numpy(np.stack([x + e + r, x + e, x + r, x]))
            f = m(z.reshape(-1, x.shape[-1])).numpy().reshape(z.shape)
        np.testing.assert_array_equal(representations(x, e, r, f)[0], 0)
    changed = np.max(abs(clean["prob"][0, 8:] - damaged["prob"][0, 8:]))
    task.io.save(
        dest,
        {
            "run": RUN[name],
            "registration": task.REG,
            "source": INPUT,
            "name": name,
            "arms": task.ARMS,
            "prefix": prefix,
            "model": FILES[name][2],
            "seconds": perf_counter() - start,
            "changed": float(changed),
            "restored": 0.0,
            "batchError": float(clean["batchError"]),
            "axes": "corners=[both,episode,relation,empty],row,order,coordinate; scores=arm,row,order; prob=arm,row; damaged prefix=first development experience replaced with second",
        },
        {
            **clean,
            **{"damaged_" + k: v for k, v in damaged.items()},
            "recovered": recovered["prob"],
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
