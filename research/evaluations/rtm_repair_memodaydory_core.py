"""Common Dory tokenization, matched features and resource isolation."""

import hashlib
import os
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory

REV = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
HASHES = {
    "model-00001-of-00002.safetensors": "70f5fb2adc2f8669d6911e2c8c0cc727cd71d9de1add331210d93b37776a04d5",
    "model-00002-of-00002.safetensors": "8c114c5b2c4ea0a2b40894339b61589da09624ce678a693e006e6163cd5da478",
    "config.json": "7fb26c7c33532b8274c150c00b412e771c2d8cd051cf92dbd269efbda3ee8105",
    "model.safetensors.index.json": "5af39daa3a27f1f9faa1f59aa29c1780faf7e579b9ccaf734714b713e878c23f",
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
}
YN = (13830, 3501)


def exclusive():
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    if set(pids.split()) - {str(os.getpid())}:
        raise RuntimeError("GPU in use, defer")


def load(path, backend):
    exclusive()
    for f, digest in HASHES.items():
        with (path / f).open("rb") as s:
            if hashlib.file_digest(s, "sha256").hexdigest() != digest:
                raise ValueError(f)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(975201)
    return Dory.load(path, backend)


def pack(path, rows, index):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    assert [encode(s) for s in (" Yes", " No")] == [[k] for k in YN]
    seq = []
    loc = []
    for j, pairs in enumerate(index):
        row = rows[j // 4, j % 2]
        for first, second in pairs:
            for use in range(2):
                ids = [1] + encode("Answer Yes or No.\nRecord A: " + row[2 + first])
                a = len(ids) - 1
                ids.extend(encode("\nRecord B: " + row[2 + second]))
                b = len(ids) - 1
                ids.extend(
                    encode(
                        "\nUse only record "
                        + "AB"[use]
                        + ".\nQuestion: "
                        + row[j // 2 % 2]
                        + "\nAnswer:"
                    )
                )
                seq.append(ids)
                loc.append((len(ids) - 1, b if use else a, a if use else b))
    ids = np.zeros((len(seq), max(map(len, seq))), np.int64)
    for i, line in enumerate(seq):
        ids[i, : len(line)] = line
    return ids, np.array(loc)


def features(x, pos, remove=False):
    i, last, left, right = pos
    diff = F.normalize(x[i, left] - x[i, right], dim=-1)
    unit = F.normalize(x[i, last], dim=-1)
    if remove:
        diff = torch.zeros_like(diff)
    return torch.cat((unit, diff, torch.ones_like(unit[:, :1])), dim=1)


def positions(loc):
    return (torch.arange(len(loc), device=loc.device), *loc.unbind(1))


def margin(m, x, pos):
    return x[pos[:2]] @ (m.w["lm_head.weight"][YN[0]] - m.w["lm_head.weight"][YN[1]])


def shifted(x, pos, delta):
    state = x.clone()
    state[pos[:2]] = x[pos[:2]] + delta
    return state


def writer(state, pos, feat, params):
    coefficient, basis = params
    delta = (feat @ coefficient) @ basis
    budget = 0.05 * state[pos[:2]].norm(dim=-1, keepdim=True)
    return delta * (
        budget / delta.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    ).clamp_max(1.0)
