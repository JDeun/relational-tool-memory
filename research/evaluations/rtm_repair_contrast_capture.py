"""R6829/30. Record four matched prompt variants at three depths of frozen models."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoints
import rtm_repair_contrast_data as src
import torch

io, PINS = src.io, src.PINS


def save(state, idx):
    def take(module, args):
        if idx in state or args[0].ndim != 3:
            raise ValueError("Expected one visit per residual checkpoint")
        state[idx] = args[0][:, -1].detach().clone()

    return take


@torch.no_grad()
def capture(net, tokens, ids):
    text = net.model.language_model
    n = len(text.layers)
    at = (n // 2, 3 * n // 4, n)
    buf = {}
    with ExitStack() as stack:
        for i, module in enumerate((text.layers[at[0]], text.layers[at[1]], text.norm)):
            stack.enter_context(module.register_forward_pre_hook(save(buf, i)))
        logits = (
            net(input_ids=tokens, use_cache=False, logits_to_keep=1)
            .logits[:, -1, ids]
            .clone()
        )
    state = torch.stack([buf[i] for i in range(3)], 1)
    if state.dtype != torch.float32 or not torch.isfinite(state).all():
        raise ValueError("Invalid hidden state dtype or values")
    head = net.lm_head
    bias = None if head.bias is None else head.bias[ids]
    rebuilt = torch.nn.functional.linear(text.norm(buf[2]), head.weight[ids], bias)
    cap = getattr(text.config, "final_logit_softcapping", None)
    if cap is not None:
        rebuilt = (rebuilt / cap).tanh() * cap
    error = (logits - rebuilt).abs()
    if error.max() > 0.002:
        raise ValueError(f"Head replay differs by {float(error.max())}")
    return state.cpu().numpy(), logits.cpu().numpy(), error.cpu().numpy(), at


@torch.no_grad()
def run(name, model, root, out):
    torch.set_num_threads(4)
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6829 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    f = root / src.DEST.name
    texts = io.load(f, PINS[6828])["prompt"]
    ref = root / f"rtm-autoresearch-{6774 + j}-prefix-repair-cautious-{name}.json"
    if (
        io.sha(ref) != PINS[6774 + j]
        or json.loads(f.read_text())["registration"] != src.REG
        or texts.shape != (96, 2, 2)
        or len(set(texts.flat)) != 384
    ):
        raise ValueError("Input mismatch")
    net, tok, rev, mapped = checkpoints.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != json.loads(ref.read_text())["revision"]
    ):
        raise ValueError("Unexpected model or unfrozen parameters")
    versions = [p._version for p in net.parameters()]
    ids, prefix = checkpoints.alternatives(tok)
    rows = {}
    lengths = np.zeros(384, int)
    seen = []
    for step, (indices, tokens) in enumerate(checkpoints.batches(tok, texts.ravel())):
        hidden, logits, error, at = capture(net, tokens, ids)
        lengths[indices] = tokens.shape[1]
        for name_, array in (
            ("hidden", hidden),
            ("logits", logits),
            ("replayError", error),
        ):
            if name_ not in rows:
                rows[name_] = np.empty((384, *array.shape[1:]), array.dtype)
            rows[name_][indices] = array
        seen.extend(indices)
        if step % 8 == 0 or len(seen) == 384:
            print(
                "read",
                len(seen),
                "/384",
                at,
                round(perf_counter() - tic, 2),
                flush=True,
            )
    np.testing.assert_array_equal(np.sort(seen), np.arange(384))
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(a).all() for a in rows.values()
    ):
        raise ValueError("Weights changed or outputs invalid")
    rows["length"] = lengths
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "sources": [PINS[6774 + j], PINS[6828]],
            "seconds": perf_counter() - tic,
            "ids": ids,
            "prefix": prefix,
            "depths": at,
            "layout": "Old 48 followed by new 48, role (first, last), placement, then residual depth and feature or logits A,B. Final two logits independently rebuilt from norm input and native head.",
        },
        {k: v.reshape(96, 2, 2, *v.shape[1:]) for k, v in rows.items()},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
