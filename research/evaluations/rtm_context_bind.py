"""R5841/42. Replay each memory write through the actual final residual and LM readout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_context_binding as binding
import rtm_context_read as capture
import torch

read, io = capture.read, capture.io
RUN = {"qwen": 5841, "gemma": 5842}
REG = capture.REG
SOURCE = {
    "qwen": "775c14157d684255107c0b33bda47a01f3a12bbcf2a9d78dbbf83afee76e456d",
    "gemma": "be2fcbb159e85fcc5404b4932c6ddb1eb26e7346f1f4ea54d58a8dd9186695dc",
}


def resume(text, values, residual, gate, name):
    block = text.layers[-1]
    y = block.mlp(values)
    if name == "gemma":
        if block.enable_moe_block:
            raise ValueError("Unexpected expert block")
        y = block.post_feedforward_layernorm(y)
    h = residual + y
    if name == "gemma":
        if block.hidden_size_per_layer_input:
            a = block.act_fn(block.per_layer_input_gate(h)) * gate
            h = h + block.post_per_layer_input_norm(block.per_layer_projection(a))
        h = h * block.layer_scalar
    return text.norm(h)


def forward_tail(net, rows, inputs, name):
    text = net.model.language_model
    chunks = []
    for start in range(0, inputs.shape[1], 16):
        sl = slice(start, start + 16)
        values = torch.from_numpy(np.ascontiguousarray(inputs[:, sl])).float()
        residual = torch.from_numpy(rows["residual"][sl])
        gate = torch.from_numpy(rows["gate"][sl])
        chunks.append(resume(text, values, residual[None], gate[None], name))
    result = torch.cat(chunks, dim=1)
    if not torch.isfinite(result).all():
        raise ArithmeticError("Nonfinite representations")
    return result


def logits(net, h, ids, cap):
    output = h.double() @ net.lm_head.weight[ids].double().T
    return (cap * (output / cap).tanh() if cap else output).numpy()


def live(net, tok, strings, inputs, reference, ids):
    # Run an actual end-to-end MLP input intervention in two batches.
    # Duplicate the original padding-free grouping and touch the last token only.
    block = net.model.language_model.layers[-1]
    groups = list(read.batches(tok, strings))
    errors = []
    checked = []
    for indices, tokens in (groups[0], groups[-1]):

        def intervene(module, args, indices=indices):
            x = args[0].clone()
            x[:, -1] = torch.from_numpy(inputs[1, indices]).to(x)
            return (x, *args[1:])

        with block.mlp.register_forward_pre_hook(intervene):
            out = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, ids]
                .numpy()
            )
        errors.append(float(np.max(np.abs(out - reference[1, indices]))))
        checked.extend(indices)
    if not np.isfinite(errors).all() or max(errors) > 0.001:
        raise ArithmeticError(f"Live memory replay changed logits {errors}")
    return checked, errors


@torch.no_grad()
def evaluate(net, tok, name, rows, questions, metadata, live_rows=None):
    x = rows["mlpInput"]
    record = rows["record_mlpInput"]
    ids = questions["ids"].copy()
    center = questions["devNotes"]
    e, r = binding.writes(x, record, ids, center)
    inputs = binding.inputs(x, e, r)
    result = forward_tail(net, rows, inputs, name)
    token_ids = metadata["question"]["tokenIds"]
    cap = metadata["question"]["softcap"]
    projected = logits(net, result, token_ids, cap)
    gap = float(np.max(abs(projected[0] - rows["logits"])))
    if not np.isfinite(gap) or gap > 1e-3:
        raise ArithmeticError(f"No-write replay mismatch {gap}")
    subset = np.arange(len(x)) if live_rows is None else live_rows
    checked, errors = live(
        net,
        tok,
        questions["prompts"][subset],
        inputs[:, subset],
        projected[:, subset],
        token_ids,
    )
    checked = subset[checked].tolist()
    # Swap the link between a historical operation and its diagnostic,
    # leaving the actual prompt, earlier activations and checkpoint fixed.
    ids[:, 1:] = ids[:, 1:][:, ::-1].copy()
    ec, rc = binding.writes(x, record, ids, center)
    np.testing.assert_array_equal(ec, e)
    np.testing.assert_array_equal(rc, -r)
    damaged = forward_tail(net, rows, binding.inputs(x, ec, rc), name)
    broken = logits(net, damaged, token_ids, cap)
    ids[:] = questions["ids"]
    er, rr = binding.writes(x, record, ids, center)
    restored = forward_tail(net, rows, binding.inputs(x, er, rr), name)
    if not torch.equal(restored, result):
        raise ArithmeticError("Restoration failed")
    np.testing.assert_array_equal(logits(net, restored, token_ids, cap), projected)
    for a, b in ((e, np.zeros_like(r)), (np.zeros_like(e), r)):
        f = forward_tail(net, rows, binding.inputs(x, a, b), name)
        if ((f[1] - f[2]) - (f[3] - f[0])).abs().max() > 1e-6:
            raise ArithmeticError("Interaction survived channel removal")
    meta = {
        "replayError": gap,
        "liveIndices": checked,
        "liveError": errors,
        "changed": float(abs(broken[1] - projected[1]).max()),
        "restored": 0,
    }
    raw = {
        "h": result.numpy(),
        "logits": projected,
        "e": e,
        "r": r,
        "badH": damaged.numpy(),
        "badLogits": broken,
    }
    return meta, raw


def main(name, model, data, out):
    torch.set_num_threads(4)
    rows = io.load(data, SOURCE[name])
    meta = json.loads(data.read_text())
    questions = io.load(
        data.with_name("rtm-autoresearch-5838-context-text.json"), capture.SOURCE
    )
    if (
        meta["name"] != name
        or meta["registration"] != REG
        or meta["ordinary"] != [6, 0]
    ):
        raise ValueError("Unknown saved readout")
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-context-bind-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = read.reader(name, model, out)
    if (
        revision != meta["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Expected locked frozen model")
    ordinary = read.ordinary(net, tok)
    versions = [p._version for p in net.parameters()]
    start = perf_counter()
    status, raw = evaluate(net, tok, name, rows, questions, meta)
    seconds = perf_counter() - start
    after = read.ordinary(net, tok)
    if (
        not torch.equal(ordinary, after)
        or not ordinary.isfinite().all()
        or len(after) != 6
        or [p._version for p in net.parameters()] != versions
    ):
        raise ArithmeticError("Checkpoint or ordinary answers changed")
    io.save(
        dest,
        {
            "run": RUN[name],
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "source": SOURCE[name],
            "registration": REG,
            "seconds": seconds,
            "ordinary": [6, 0],
            "axes": "h=write [none,both,episode,relation,then four permuted],prompt,hidden; logits end [A,B]; bad prefix=diagnostic links exchanged",
            **status,
        },
        raw,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    main(**vars(parser.parse_args()))
