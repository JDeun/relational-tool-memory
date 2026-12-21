"""R6836/37. Learn a shared intervention at two internal residual positions."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_impulse_data as src
import torch

io, PINS = src.io, src.PINS


def placed(z):
    if z.shape[1:3] != (2, 2):
        raise ValueError("Four matched prompts required")
    a = z.astype(float)
    return (a[:, 0, 0] - a[:, 0, 1] - a[:, 1, 0] + a[:, 1, 1]) / 4


def fit(gradient, p):
    if (
        gradient.ndim != 5
        or gradient.shape[:4] != (48, 2, 2, 2)
        or p.shape != (48,)
        or not np.isfinite(gradient).all()
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Missing historical prompts or invalid priors")
    design = placed(gradient).reshape(48, -1)
    scale = np.sqrt(np.square(design).sum() / 48)
    if scale <= 0:
        raise ValueError("No gradient")
    x = design / scale
    coefficient = x.T @ np.linalg.solve(x @ x.T + np.eye(48), 2 * p - 1)
    if not np.linalg.norm(coefficient) > 0:
        raise ValueError("Empty priority direction")
    return coefficient.reshape(gradient.shape[3:]), np.asarray(scale)


def direction(coef):
    return torch.from_numpy(src.SCALE * coef / np.linalg.norm(coef)).float()


def intervene(net, tokens, ids, write, norm=None):
    """Only the final token is changed. Both scales are from a clean pass."""
    layers = net.model.language_model.layers
    if write.ndim != 3 or write.shape[:2] != (len(tokens), 2):
        raise ValueError("Wrong intervention shape")
    scales = {}

    def hook(i):
        def add(module, args):
            x = args[0]
            if i in scales or x.ndim != 3 or x.shape[-1] != write.shape[-1]:
                raise ValueError("Unexpected hidden state")
            scales[i] = x[:, -1].detach().norm(dim=-1) if norm is None else norm[:, i]
            last = x[:, -1] + scales[i][:, None] * write[:, i]
            return (torch.cat([x[:, :-1], last[:, None]], dim=1), *args[1:])

        return add

    with ExitStack() as stack:
        for i, t in enumerate((len(layers) // 2, 3 * len(layers) // 4)):
            stack.enter_context(layers[t].register_forward_pre_hook(hook(i)))
        out = net(input_ids=tokens, use_cache=False, logits_to_keep=1)
    y = out.logits[:, -1, ids]
    return y, torch.stack([scales[0], scales[1]], dim=1)


@torch.enable_grad()
def gradient(net, tokens, ids):
    d = net.lm_head.weight.shape[-1]
    write = torch.zeros((len(tokens), 2, d), dtype=torch.float32, requires_grad=True)
    y, norm = intervene(net, tokens, ids, write)
    (g,) = torch.autograd.grad((y[:, 0] - y[:, 1]).sum(), write)
    if not torch.isfinite(g).all() or not (norm > 0).all():
        raise ValueError("Invalid derivative")
    return y.detach().numpy(), norm.numpy(), g.detach().numpy()


@torch.no_grad()
def apply(net, tokens, ids, norm, coefficient):
    v = direction(coefficient)

    def run(sign):
        w = (sign * v).expand(len(tokens), -1, -1)
        return intervene(net, tokens, ids, w, torch.from_numpy(norm))[0]

    return torch.stack((run(1), run(-1)), 1).numpy()


def learn(g, data, j):
    old = g[:192].reshape(48, 2, 2, 2, -1)
    p = data["p"][j]
    flipped = p.copy()
    groups = data["groups"]
    flipped[groups] = np.roll(p[groups], 1, axis=1)
    a, s = fit(old, p)
    rotated, _ = fit(old, flipped)
    bad, _ = fit(old, data["badP"][j])
    after, _ = fit(old, data["restoredP"][j])
    np.testing.assert_array_equal(a, after)
    if np.array_equal(a, bad):
        raise ValueError("No change after the prescribed transcription error")
    return {
        "scale": s,
        "coef": a,
        "rotated": rotated,
        "wrongCoef": bad,
        "restoredCoef": after,
    }


def run(name, model, root, out):
    torch.set_num_threads(4)
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6836 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    f = root / src.DEST.name
    data = io.load(f, PINS[6835])
    ref = root / f"rtm-autoresearch-{6774 + j}-prefix-repair-cautious-{name}.json"
    if (
        io.sha(ref) != PINS[6774 + j]
        or json.loads(f.read_text())["registration"] != src.REG
    ):
        raise ValueError("Reference mismatch")
    net, tok, rev, mapped = checkpoint.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != json.loads(ref.read_text())["revision"]
    ):
        raise ValueError("Unexpected model, mode or version")
    versions = [p._version for p in net.parameters()]
    ids, prefix = checkpoint.alternatives(tok)
    prompts = data["prompt"].ravel()
    fields = {}
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, prompts)):
        values = gradient(net, tokens, ids)
        for key, val in zip(("base", "norm", "gradient"), values, strict=True):
            if key not in fields:
                fields[key] = np.empty((384, *val.shape[1:]), val.dtype)
            fields[key][idx] = val
        seen.extend(idx)
        if step % 6 == 0 or len(seen) == 384:
            print(
                "gradient",
                len(seen),
                "/384",
                round(perf_counter() - tic, 2),
                flush=True,
            )
    np.testing.assert_array_equal(np.sort(seen), np.arange(384))
    result = learn(fields["gradient"], data, j)
    training = perf_counter() - tic
    norm = fields["norm"][192:]
    signed = np.empty((192, 2, 2), np.float32)
    seen = []
    for step, (idx, tokens) in enumerate(checkpoint.batches(tok, prompts[192:])):
        signed[idx] = apply(net, tokens, ids, norm[idx], result["coef"])
        seen.extend(idx)
        if step % 6 == 0 or len(seen) == 192:
            print(
                "write", len(seen), "/192", round(perf_counter() - tic, 2), flush=True
            )
    np.testing.assert_array_equal(np.sort(seen), np.arange(192))
    wrong = np.empty_like(signed[:4])
    check = np.empty_like(wrong)
    for idx, tokens in checkpoint.batches(tok, prompts[192:196]):
        wrong[idx] = apply(net, tokens, ids, norm[idx], result["wrongCoef"])
        check[idx] = apply(net, tokens, ids, norm[idx], result["restoredCoef"])
    result.update(wrong=wrong, check=check, signed=signed.reshape(48, 2, 2, 2, 2))
    result.update({k: a.reshape(96, 2, 2, *a.shape[1:]) for k, a in fields.items()})
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in result.values()
    ):
        raise ValueError("Nonfinite result or mutated backbone")
    depth = len(net.model.language_model.layers)
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "sources": [PINS[6774 + j], PINS[6835]],
            "seconds": perf_counter() - tic,
            "setupAndDerivatives": training,
            "relativeNorm": src.SCALE,
            "depths": [depth // 2, 3 * depth // 4],
            "ids": ids,
            "prefix": prefix,
            "layout": "384 original logits, pre-intervention norms, and per-prompt gradients at two residuals by ticket, role, placement. Coefficients fitted from first 48 tickets only. Signed full-model logits by new ticket, role, placement, intervention sign and A/B. Wrong and restored reruns on the first four new displays.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
