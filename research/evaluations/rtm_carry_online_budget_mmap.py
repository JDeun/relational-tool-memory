"""CPU fallback for the R3250 Gemma reader. Preserve FP32 values with file-backed storage."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import rtm_carry_online_budget_transfer as transfer
import torch
from transformers import core_model_loading as loading

ORIGINAL = loading._materialize_copy


class Backed:
    def __init__(self, folder):
        self.folder = folder
        self.count = 0
        self.bytes = 0

    def copy(self, tensor, device=None, dtype=None):
        src = tensor[...]
        if (
            src.numel() < 262144
            or src.dtype != torch.bfloat16
            or dtype != torch.float32
            or not src.is_contiguous()
            or (device is not None and torch.device(device).type != "cpu")
        ):
            return ORIGINAL(src, device, dtype)
        # The temporary file is unlinked on close. Its mapping lives as long
        # as a parameter references the storage. Limit cast buffers to 16 MiB.
        with tempfile.NamedTemporaryFile(dir=self.folder) as f:
            flat = torch.from_file(f.name, shared=True, size=src.numel(), dtype=dtype)
            for out, part in zip(
                flat.split(4194304), src.view(-1).split(4194304), strict=True
            ):
                ref = part.to(device=device, dtype=dtype)
                out.copy_(ref)
                assert torch.equal(out.view(torch.int32), ref.view(torch.int32))
        self.count += 1
        self.bytes += flat.nbytes
        if self.count % 100 == 0:
            print("mapped", self.count, self.bytes, flush=True)
        return flat.view(src.shape)


def test():
    with tempfile.TemporaryDirectory() as folder:
        store = Backed(folder)
        for x in (
            torch.arange(300000).bfloat16().reshape(500, 600),
            torch.zeros((3, 8)),
            torch.zeros(4200000, dtype=torch.bfloat16),
        ):
            y = store.copy(x, "cpu", torch.float32)
            assert torch.equal(y, ORIGINAL(x, "cpu", torch.float32))
        assert store.count == 2 and not list(Path(folder).iterdir())


if __name__ == "__main__":
    torch.set_num_threads(4)
    test()
    if len(sys.argv) > 1:
        checkpoint, name, path, lock = sys.argv[1:]
        assert name == "gemma-e2b" and os.environ["HF_DEACTIVATE_ASYNC_LOAD"] == "1"
        store = Backed(Path(path).parent)
        with patch.object(loading, "_materialize_copy", store.copy):
            transfer.port(checkpoint, name, path, lock)
        print("file-backed tensors", store.count, store.bytes, flush=True)
        assert store.bytes > 10_000_000_000
