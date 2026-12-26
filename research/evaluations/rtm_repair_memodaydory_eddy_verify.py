"""Independent FP64 rank-one update against sealed FERRY state transitions.

Read only the original and edited routing records. No probe response, target,
model reload or training. Cross-check the committed hashes before loading.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_ferry_policy as p
import torch
from torch.nn import functional as F


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def check(src, root):
    for stem in ("capture", "policy"):
        record = src / (stem + ".sha256")
        files = {
            name: digest
            for digest, name in (row.split() for row in record.read_text().splitlines())
        }
        names = {stem + ".npz", stem + ".json"}
        if stem == "policy":
            names.add("choices.json")
        if set(files) != names or any(
            sha((src if name == "choices.json" else root) / name) != digest
            for name, digest in files.items()
        ):
            raise ValueError("FERRY artifact changed")
        header = json.loads((root / (stem + ".json")).read_text())
        if header["stage"] != stem or header["raw"] != files[stem + ".npz"]:
            raise ValueError("Incorrect header")
        if stem == "policy" and any(
            header["inputs"][name] != sha(src / name)
            for name in ("history.json", "capture.sha256")
        ):
            raise ValueError("Ledger or capture changed")


def correct(model, role, sign, key, query, beta, response):
    """Apply the changed binding only, keeping all operators fixed."""
    n, d = key.shape
    if (
        query.shape != key.shape
        or response.ndim != 2
        or response.shape[0] != n
        or role.shape != (n,)
        or sign.shape != (n,)
        or beta.shape != (n,)
        or not (sign.abs() == 1).all()
    ):
        raise ValueError("Invalid binding or shape")
    confidence = 2 * role[:, None] - 1
    shifted = key + model["ks"] * F.linear(confidence, model["dk.weight"]).tanh()
    unit = shifted * torch.rsqrt(shifted.square().sum(-1, keepdim=True) + 1e-6)
    scale = beta * (unit * query).sum(1) / math.sqrt(d)

    def value(b):
        return (
            model["vs"]
            * F.linear(
                torch.cat([confidence, b[:, None]], 1), model["dv.weight"]
            ).tanh()
        )

    delta = value(-sign) - value(sign)
    if delta.shape != response.shape:
        raise ValueError("Invalid value width")
    updated = response + scale[:, None] * delta
    x = updated * torch.rsqrt(updated.square().mean(1, keepdim=True) + 1e-20)
    bias = model["hidden.bias"]
    hidden = F.linear(x, model["hidden.weight"], bias).tanh() - bias.tanh()
    prob = F.linear(hidden, model["output.weight"]).flatten().sigmoid()
    if not all(torch.isfinite(v).all() for v in (scale, updated, prob)):
        raise ValueError("Nonfinite correction")
    return updated, prob, scale


def summarize(read, prob, scale, ref, lane, actions, chosen):
    n = len(scale)
    if (
        read.shape != ref.shape
        or read.shape[0] != n
        or prob.shape != (n,)
        or lane.shape != prob.shape
        or len(actions) != n
        or len(chosen) != n
        or not set(actions + chosen) <= {"0", "1"}
    ):
        raise ValueError("Wrong panel")
    dy = float((read - ref).abs().max())
    dp = float((prob - lane).abs().max())
    wrong = sum(a != b for a, b in zip(actions, chosen, strict=True))
    return {
        "rows": n,
        "positive": int((scale > 0).sum()),
        "zero": int((scale == 0).sum()),
        "negative": int((scale < 0).sum()),
        "maxReadError": dy,
        "maxLaneError": dp,
        "actionErrors": wrong,
        "passed": dy <= 1e-12 and dp <= 1e-8 and wrong == 0,
    }


@torch.inference_mode()
def audit(src, root):
    check(src, root)
    rows = json.loads((src / "history.json").read_text())["validation"]
    choices = json.loads((src / "choices.json").read_text())
    if len(rows) != 128 or set(choices) != set(p.SEEDS):
        raise ValueError("Bad validation split")
    summary = {}
    with (
        np.load(root / "capture.npz", allow_pickle=False) as cache,
        np.load(root / "policy.npz", allow_pickle=False) as raw,
    ):
        table = p.setup(rows, torch.from_numpy(raw["law"]), train=False)
        i = table["index"] + 48
        sign = p.direction(table["binding"])
        key = torch.from_numpy(cache["k"])[i, 2]
        query = torch.from_numpy(cache["backward"])[i]
        beta = torch.from_numpy(cache["beta"])[i, 2]
        if key.shape != (3072, 64) or int(i.min()) != 48 or int(i.max()) != 95:
            raise ValueError("Incorrect index or channel width")
        for seed in p.SEEDS:

            def field(name, prefix=seed + "_"):
                return torch.from_numpy(raw[prefix + name])

            model = {
                k: field("model_internal_" + k)
                for k in (
                    "ks",
                    "vs",
                    "dk.weight",
                    "dv.weight",
                    "hidden.weight",
                    "hidden.bias",
                    "output.weight",
                )
            }
            read, prob, scale = correct(
                model, field("role"), sign, key, query, beta, field("internal_far")
            )
            if read.shape != (3072, 32):
                raise ValueError("Incorrect output width")
            actions = p.digits(p.choose_lane(prob, table["m"], float(raw["noise"])))
            summary[seed] = summarize(
                read,
                prob,
                scale,
                field("edited_far"),
                field("mix_edited"),
                actions,
                choices[seed]["edited"],
            )
    with (root / "scalar.json").open("x") as out:
        json.dump(summary, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    print("completed scalar", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    audit(*map(Path, sys.argv[1:]))
