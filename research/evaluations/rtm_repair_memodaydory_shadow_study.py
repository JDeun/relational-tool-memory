"""Synthetic post-write routing. Does not load panel text, labels or learned weights."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_shadow_model import MODES, Shadow

REG = "ee3257b20e14faa07626f6c9cb4c65604408a0b1"
SEEDS = tuple(range(985001, 985009))
EPS = {"float32": 2e-5, "float64": 1e-12}


@torch.no_grad()
def sample(dtype, seed):
    cfg, w, ids, loc, heads = fixture(dtype, seed)
    net = Shadow(cfg, w, chunk=2)
    with patch.object(core, "YN", (1, 2)):
        result = [net.compare(ids, loc, heads, mode) for mode in MODES]
        arrays = {k: torch.stack([r[k] for r in result]).numpy() for k in result[0]}
        for mode in ("learned", "plain", "reverse"):
            arrays["full_" + mode] = net.write(ids, loc, *heads, mode)[5].numpy()
        for key, head in zip(
            ("relation", "theta", "vector", "direct", "mean"), heads, strict=True
        ):
            arrays["head_" + key] = head.numpy()
    return arrays


def sweep():
    out = {}
    for name in EPS:
        rows = [sample(getattr(torch, name), seed) for seed in SEEDS]
        for k in rows[0]:
            out[name + "_" + k] = np.stack([r[k] for r in rows])
    return out


def meta():
    return {
        "registration": REG,
        "seeds": list(SEEDS),
        "dtype": EPS,
        "paths": list(MODES),
        "version": torch.__version__,
        "threads": 1,
        "threshold": 0.25,
        "loops": 1,
        "chunk": 2,
    }


def collect(folder):
    folder.mkdir()
    io.save(folder / "shadow.json", meta(), sweep())


def equality(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def difference(ref, new):
    if ref.shape != new.shape:
        raise ValueError("Mismatched fields")
    diff = np.abs(new.astype(float) - ref.astype(float))
    return float(np.max(diff / (1 + np.abs(ref)), initial=0))


def evidence(x, eps):
    def field(k, arm):
        return x[k][:, MODES.index(arm)]

    h = field("h", "learned")
    vector = x["head_vector"]
    delta = field("amplitude", "learned")[..., None] * vector[:, None]
    check = {}
    numeric = {}
    counts = {}
    for mode in MODES:

        def col(k, mode=mode):
            return field(k, mode)

        changed = mode in ("learned", "restored", "reverse")
        ref = "reverse" if mode == "reverse" else "learned" if changed else "plain"
        write = (
            delta
            if mode in ("learned", "restored")
            else -delta
            if mode == "reverse"
            else np.zeros_like(delta)
        )
        post = h.copy()
        active = (write != 0).any(axis=2)
        post[active] += write[active]
        check[mode + "_intervention"] = (
            equality(h, col("h"))
            and equality(post, col("post"))
            and np.array_equal(write, col("delta"))
        )
        check[mode + "_original"] = equality(field("pre", "learned"), col("pre"))
        if mode != "erase":
            check[mode + "_raw"] = all(
                equality(col(k), field(k, "learned"))
                for k in ("raw", "gate", "amplitude")
            )
        else:
            check["empty"] = not any(
                col(k).any()
                for k in ("gate", "raw", "sent", "amplitude", "delta", "change")
            )
        keep = col("pending")
        score = col("score")
        strong = np.abs(score) >= 0.25
        peer = np.arange(8) ^ 1
        raw = np.repeat(col("raw"), 2, axis=1)
        sent = (~strong) & strong[:, peer] & (np.abs(raw) >= 0.25)
        early = np.where(sent, (score[:, peer] > 0) ^ (raw > 0), score > 0)
        check[mode + "_route"] = all(
            np.array_equal(a, b)
            for a, b in (
                (strong, col("strong")),
                (sent, col("sent")),
                (~(strong | sent), keep),
                (np.where(keep, col("final") > 0, early), col("bits")),
            )
        )
        change = col("amplitude").astype(float)
        if mode == "average":
            change = change * x["head_mean"][:, None]
        elif mode == "proxy":
            unit = h.astype(float) / np.maximum(
                1e-12, np.linalg.norm(h.astype(float), axis=-1, keepdims=True)
            )
            change = change * np.einsum(
                "nrd,nd->nr", unit, x["head_direct"].astype(float)
            )
        else:
            change = np.zeros_like(change)
        numeric[mode + "_change"] = difference(change, col("change"))
        check[mode + "_emptyTail"] = (
            not col("tail")[~keep].any() and not col("final")[~keep].any()
        )
        expected = x["full_" + ref].astype(float)
        numeric[mode + "_tail"] = difference(expected[keep], col("tail")[keep])
        numeric[mode + "_final"] = difference(
            (expected + change)[keep], col("final")[keep]
        )
        check[mode + "_suffixSigns"] = bool(
            np.array_equal((expected + change)[keep] > 0, col("bits")[keep])
        )
        counts[mode] = {
            "strong": int(strong.sum()),
            "sent": int(sent.sum()),
            "pending": int(keep.sum()),
            "written": int(active.sum()),
            "writtenPending": int((keep & active).sum()),
        }
    check["restore"] = all(
        equality(v[:, 0], v[:, -1])
        for k, v in x.items()
        if not k.startswith(("head_", "full_"))
    )
    for mode in ("scalar", "average", "proxy"):
        check[mode + "_sameExit"] = all(
            equality(field(k, "learned"), field(k, mode))
            for k in ("strong", "sent", "pending")
        )
        early = ~field("pending", "learned")
        check[mode + "_earlyBits"] = equality(
            field("bits", "learned")[early], field("bits", mode)[early]
        )
    numeric["projection"] = difference(
        field("score", "learned"), field("score", "scalar")
    )
    common = field("pending", "learned") & field("pending", "scalar")
    delta_tail = field("tail", "learned")[common] - field("tail", "scalar")[common]
    return {
        "passed": all(check.values()) and max(numeric.values()) <= eps,
        "tests": check,
        "scaled": numeric,
        "counts": counts,
        "maxTailEffect": float(np.max(np.abs(delta_tail), initial=0)),
        "changedTails": int((delta_tail != 0).sum()),
        "maxReadDifference": float(
            np.max(np.abs(field("score", "learned") - field("score", "scalar")))
        ),
        "pendingMaskChangesFromPlain": int(
            (field("pending", "learned") != field("pending", "plain")).sum()
        ),
        "pendingFlips": int(
            (field("bits", "learned")[common] != field("bits", "scalar")[common]).sum()
        ),
    }


def audit(folder, seal):
    path = folder / "shadow.json"
    data = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **meta(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Changed protocol")
    new = sweep()
    if set(data) != set(new) or not all(
        equality(a, new[k]) and np.isfinite(a).all() for k, a in data.items()
    ):
        raise ValueError("Reproduction failed")
    return {
        "seal": seal,
        "registration": REG,
        "checks": {
            name: evidence(
                {
                    k.removeprefix(name + "_"): a
                    for k, a in data.items()
                    if k.startswith(name + "_")
                },
                eps,
            )
            for name, eps in EPS.items()
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        collect(folder)
    elif len(sys.argv) == 3:
        print(json.dumps(audit(folder, sys.argv[2]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit("DIR [MANIFEST_SHA256]")
