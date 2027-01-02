"""R5809/10. Read two option orders from a frozen language model, without a scoring key."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_regex_alert as io
import torch

INPUT = "16e1bdd7f6c3c77aa0c0b8e3cd97e6f20af9b3fa9f873778f36d7401e637a97f"
REG = "f4858f4f090c783fcf984d37d822111ec047ae84"
RUN = {"qwen": 5809, "gemma": 5810}


def reader(name, folder, out):
    if name == "qwen":
        import qwen35_checkpoint as q

        model, tok = q.load_checkpoint(folder)
        return model, tok, q.REVISION, 0
    from rtm_carry_online_budget_confirmation_cross_read import gemma_reader

    frozen, _, size, revision = gemma_reader(folder, out)
    return frozen.model, frozen.tokenizer, revision, size


def alternatives(tok):
    for prefix in (" ", ""):
        ids = [
            tok(prefix + letter, add_special_tokens=False).input_ids
            for letter in ("A", "B")
        ]
        if (
            all(len(t) == 1 for t in ids)
            and ids[0] != ids[1]
            and all(
                tok.decode(t) == prefix + letter
                for t, letter in zip(ids, ("A", "B"), strict=True)
            )
        ):
            return [v[0] for v in ids], prefix
    raise ValueError("Expected two comparable single tokens")


def batches(tok, prompts):
    groups = {}
    for i, prompt in enumerate(prompts):
        ids = tok(str(prompt), return_tensors="pt").input_ids[0]
        groups.setdefault(len(ids), []).append((i, ids))
    for length in sorted(groups):
        group = groups[length]
        for start in range(0, len(group), 8):
            indices, rows = zip(*group[start : start + 8], strict=True)
            yield list(indices), torch.stack(rows)


@torch.no_grad()
def ordinary(model, tokenizer):
    from rtm_trust_local_qwen import ORDINARY

    return torch.cat(
        [
            model(
                input_ids=tokenizer(p, return_tensors="pt").input_ids,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .clone()
            for p in ORDINARY
        ]
    )


@torch.no_grad()
def read(model, tok, prompts):
    head = model.lm_head
    ids, prefix = alternatives(tok)
    text = model.model.language_model
    block = text.layers[-1]
    results = {}
    ids_dump = {}
    maximum = 0.0
    cap = getattr(text.config, "final_logit_softcapping", None)
    labels = head.weight[ids].detach().double()

    def save(key, buf):
        def capture(module, inputs):
            if key in buf:
                raise ValueError("Unexpected repeated layer")
            buf[key] = inputs[0][:, -1].detach().clone()

        return capture

    lengths = []
    for indices, x in batches(tok, prompts.ravel()):
        features = {}
        with (
            head.register_forward_pre_hook(save("hidden", features)),
            block.mlp.register_forward_pre_hook(save("mlpInput", features)),
        ):
            y = (
                model(input_ids=x, use_cache=False, logits_to_keep=1)
                .logits[:, -1, ids]
                .clone()
            )
        if set(features) != {"hidden", "mlpInput"} or not all(
            torch.isfinite(a).all() for a in (*features.values(), y)
        ):
            raise ArithmeticError("Missing or nonfinite features")
        raw = features["hidden"].double() @ labels.T
        expected = raw if not cap else cap * (raw / cap).tanh()
        gap = float((y - expected).abs().max())
        maximum = max(maximum, gap)
        if gap > 1e-3:
            raise ValueError(f"Option replay error {gap}")
        lengths.append(list(x.shape))
        print(
            "rows", len(indices), "tokens", x.shape[1], "max error", maximum, flush=True
        )
        for pos, idx in enumerate(indices):
            ids_dump[idx] = x[pos].numpy()
            results[idx] = {
                k: a[pos].numpy()
                for k, a in {**features, "logits": y, "projected": raw}.items()
            }
    n = prompts.size
    arrays = {
        k: np.stack([results[i][k] for i in range(n)]).reshape(*prompts.shape, -1)
        for k in results[0]
    }
    lengths_by_row = np.array([len(ids_dump[i]) for i in range(n)])
    arrays["tokens"] = np.concatenate([ids_dump[i] for i in range(n)])
    arrays["lengths"] = lengths_by_row.reshape(prompts.shape)
    return {
        "tokenIds": ids,
        "prefix": prefix,
        "softcap": cap,
        "batches": lengths,
        "maxLogitError": maximum,
    }, arrays


def run(name, model, data, out):
    torch.set_num_threads(4)
    x = io.load(data, INPUT)
    if set(x) != {"messages", "prompts"} or x["prompts"].shape != (16, 2):
        raise ValueError("Unexpected prompt inputs")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-failure-log-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    frozen, tok, revision, mapped = reader(name, model, out)
    if frozen.training or any(p.requires_grad for p in frozen.parameters()):
        raise ValueError("Backbone must be frozen")
    before = ordinary(frozen, tok)
    start = perf_counter()
    meta, arrays = read(frozen, tok, x["prompts"])
    seconds = perf_counter() - start
    after = ordinary(frozen, tok)
    if not (
        before.shape[0] == 6 and before.isfinite().all() and torch.equal(before, after)
    ):
        raise ValueError("Ordinary logits changed")
    io.save(
        dest,
        {
            "run": RUN[name],
            "registration": REG,
            "name": name,
            "source": INPUT,
            "revision": revision,
            "mapped": mapped,
            "seconds": seconds,
            "ordinary": [6, 0],
            "axes": "logits=shuffled message,order,[A,B]; hidden and mlpInput=shuffled message,order,coordinate; projected=unsquashed option logits recomputed in FP64",
            **meta,
        },
        arrays,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
