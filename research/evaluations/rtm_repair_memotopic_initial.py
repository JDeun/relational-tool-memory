"""Export and verify the exact CPU initialization used in R8087 or R8088."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memotopic_data as p
import torch
from rtm_repair_memoquotaseed_run import fingerprint
from rtm_repair_memotopic_layer import Memory


def export(source):
    if source.name not in [
        p.file(n, name).name for n, name in enumerate(p.MODELS, 8087)
    ]:
        raise ValueError("Unknown capture")
    with np.load(source.with_suffix(".npz"), allow_pickle=False) as raw:
        width = raw["slot_write.0.weight"].shape[0]
        initial = raw["initial"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(p.SEED)
        net = Memory(width)
        np.testing.assert_array_equal(initial, np.stack([fingerprint(net)] * 2))
        path = source.with_name(source.stem + "-initial.npz")
        with path.open("xb") as f:
            np.savez_compressed(
                f, **{k: v.numpy() for k, v in net.state_dict().items()}
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    export(Path(sys.argv[1]))
