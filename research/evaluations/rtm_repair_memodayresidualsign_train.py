"""R9179. Reuse the B prefix; evaluate two residual transformations on its last token."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayresidualsign_data as data


def mean_state(x, a):
    v = x + a
    if v.shape != (64, 4, 1024) or v.dtype != np.float32 or not np.isfinite(v).all():
        raise ValueError("Invalid frozen states")
    return v.astype(float).reshape(32, 2, 4, 1024).mean((0, 2)).astype(np.float32)


def check_block(block):
    from transformers.activations import SiLUActivation

    mlp = block.mlp
    if (
        block.block_type != "linear_attention"
        or not isinstance(mlp.act_fn, SiLUActivation)
        or any(m.bias is not None for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
        or block.post_attention_layernorm.__class__.__name__ != "Qwen3_5RMSNorm"
    ):
        raise ValueError("Unexpected architecture for sign identity")


def capture(block, previous):
    import torch

    check_block(block)
    output = {key: previous[key] for key in ("x", "a", "y", "minus")}
    output["origin"] = mean_state(previous["x"], previous["a"])
    center = torch.from_numpy(output["origin"]).repeat_interleave(4, dim=0)
    for key in ("zero", "center"):
        output[key] = np.empty_like(previous["x"])

    def mlp(v):
        return v + block.mlp(block.post_attention_layernorm(v))

    errors = np.empty(32)
    for i in range(32):
        sl = slice(2 * i, 2 * i + 2)
        v = torch.from_numpy(output["x"][sl] + output["a"][sl]).reshape(8, -1)
        z = mlp(v).reshape(2, 4, -1).numpy()
        errors[i] = np.max(np.abs(z - output["y"][sl]))
        output["zero"][sl] = mlp(-v).reshape(2, 4, -1).numpy()
        output["center"][sl] = mlp(2 * center - v).reshape(2, 4, -1).numpy()
    output["errors"] = errors
    return output


def main(path, dest):
    import qwen35_checkpoint as q
    import torch

    out = dest / data.file(9179, "train").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    net, _ = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    with torch.no_grad():
        values = capture(net.model.language_model.layers[16], data.prev.read(9156))
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in values.values()
    ):
        raise ValueError("Nonfinite result or altered parameters")
    data.io.save(
        out,
        {
            "run": 9179,
            "registration": data.REG,
            "sources": [data.PINS[9156]],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "layout": "B training only. Original x, a, y and negative query, per-language residual origin. Two reflected MLP states using the actual last-token MLP. Errors compare the positive branch with the original y.",
        },
        values,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
