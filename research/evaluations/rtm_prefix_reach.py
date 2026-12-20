"""R5882/83. Move prefix writing to the final block computing its own K/V pair."""

import hashlib
import inspect
import sys
from pathlib import Path

import rtm_prefix_intervene as middle
import transformers

REG = "88d3c4ec3048e51bcb95764e37de89181aba0631"


def topology(layers):
    mask = [bool(layer.self_attn.is_kv_shared_layer) for layer in layers]
    if mask != [False] * 15 + [True] * 20:
        raise ValueError("Unexpected sharing topology")
    i = mask.index(True) - 1
    for j, layer in enumerate(layers):
        a = layer.self_attn
        if bool(hasattr(a, "k_proj")) == mask[j]:
            raise ValueError("Unexpected key projection")
    return i, mask


def attend(net, tok, name, text, labels):
    if name != "gemma":
        raise ValueError("Gemma-specific diagnostic")
    layers = net.model.language_model.layers
    i, mask = topology(layers)
    cls = type(layers[i].self_attn)
    src = inspect.getsource(cls.forward)
    if (
        "shared_kv_states[self.layer_type]" not in src
        or "self.is_kv_shared_layer" not in src
    ):
        raise ValueError("Review changed attention implementation")
    topology_log = {
        "shared": mask,
        "layerTypes": [x.self_attn.layer_type for x in layers],
        "class": cls.__name__,
        "transformers": transformers.__version__,
        "sourceFileSha": hashlib.sha256(
            Path(inspect.getfile(cls)).read_bytes()
        ).hexdigest(),
        "lastWriter": i,
    }
    print("topology", topology_log, flush=True)
    meta, raw = middle.attend(net, tok, name, text, labels, block_index=i)
    return {**meta, "topology": topology_log}, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    _, name, model, data, out = sys.argv
    middle.run.run(
        name,
        Path(model),
        Path(data),
        Path(out),
        kind="attention",
        func=attend,
        registered=(5883, REG),
    )
