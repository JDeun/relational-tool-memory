"""R6296/97. Intervene before the final third of the model, then update its MLP."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_center_run as tail
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

io = cap.io
LOCK = "889d5a89a74a29f9e4ea6e7c7f273e06ae118da2"
ARMS = ("projected", "original", "full")


def geometry(a, v):
    old = v["middle"].astype(float)
    hidden = old[:384].reshape(96, 2, 2, -1)
    past = old[384:480].reshape(12, 2, 2, 2, -1)
    axes = (past[:, :, 0] - past[:, :, 1]).transpose(0, 2, 1, 3)
    diff = hidden[:, 0] - hidden[:, 1]
    family = a["family"]
    train = a["train"]
    if not (np.all(family[:48] < 6) and np.all(family[48:] >= 6)):
        raise ValueError("Invalid split")
    proj = np.zeros_like(diff)
    centered = np.zeros_like(diff)
    features = np.zeros((96, 3))
    ranks = []
    for f in range(12):
        keep = family[:48] != f
        rows = family == f
        sample = diff[:48]
        direction = sample[keep & (train == 0)].mean(0) - sample[
            keep & (train == 1)
        ].mean(0)
        matrix = np.concatenate([axes[f], direction[:, None]], axis=1)
        centered[rows] = diff[rows] - sample[keep].mean(0)
        unit = matrix / np.linalg.norm(matrix, axis=-1, keepdims=True).clip(1e-12)
        features[rows] = np.einsum("nod,okd->nok", centered[rows], unit).mean(1)
        u, s, _ = np.linalg.svd(matrix.transpose(0, 2, 1), full_matrices=False)
        rank = s > 1e-7 * s[:, :1]
        u *= rank[:, None, :]
        ranks.append(rank.sum(-1))
        coeff = np.einsum("nod,odk->nok", centered[rows], u)
        proj[rows] = np.einsum("nok,odk->nod", coeff, u)
    updates = 2 * np.stack([proj[48:], centered[48:]])
    length = np.linalg.norm(hidden[48:, 0], axis=-1)
    amplitudes = np.linalg.norm(updates, axis=-1)
    updates *= np.minimum(1, 0.1 * length / amplitudes.clip(1e-12))[..., None]
    return {
        "shift": updates.astype(np.float32),
        "dot": features,
        "ranks": np.array(ranks),
        "ratios": np.linalg.norm(updates, axis=-1) / length,
    }


def paired(batch, rows):
    result = {}
    for k in cap.old.FIELDS:
        x = batch[k][rows]
        result[k] = x.reshape(len(x) // 2, 2, x.shape[-1])
    return result


@torch.no_grad()
def validate_live(net, tok, prompts, depth, w, shift, z, d, ref, family):
    # One example per family in both orders and conflicting linkages.
    row = np.repeat([np.flatnonzero(family == k)[0] for k in range(6, 12)], 4)
    order = np.arange(len(row)) % 2
    case = np.tile([1, 1, 2, 2], 6)
    layers = net.model.language_model.layers
    errors = []
    for ix, tokens in cap.read.batches(tok, prompts[row, order]):

        def middle(module, args, ix=ix):
            x = args[0].clone()
            x[:, -1] += torch.from_numpy(shift[row[ix], order[ix]])
            return (x, *args[1:])

        def last(module, args, ix=ix):
            x = args[0].clone()
            delta = z[row[ix], case[ix]].float() @ d
            x[:, -1] += (
                0.1
                * x[:, -1].norm(dim=-1, keepdim=True)
                * w.order[order[ix], None]
                * delta
            )
            return (x, *args[1:])

        with (
            layers[depth].register_forward_pre_hook(middle),
            layers[-1].mlp.register_forward_pre_hook(last),
        ):
            actual = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, w.ids]
                .numpy()
            )
        errors.append(abs(actual - ref[row[ix], case[ix], order[ix]]).max())
    if not np.isfinite(errors).all() or max(errors) > 0.001:
        raise ValueError("Live mismatch", errors)
    return [len(row), float(max(errors))]


@torch.no_grad()
def run(name, model, root, out):
    torch.set_num_threads(4)
    started = perf_counter()
    n = cap.MODELS[name]
    dest = cap.path(out, n + 2, "apply-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def fetch(k, label):
        return io.load(
            root / f"rtm-autoresearch-{k}-prefix-repair-{label}.json", PINS[k]
        )

    a = fetch(6293, "scope-data")
    v = fetch(n, "scope-" + name)
    params = fetch(n - 31, "credit-" + name)
    calibrate = fetch(6286, "center-calibrate")
    b = fetch(6274, "stream-train")
    meta = json.loads(cap.path(root, n, name).read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
    ):
        raise ValueError("Backbone changed")
    versions = [p._version for p in net.parameters()]
    result = geometry(a, v)
    held = a["current"][48:, 0]
    family = a["family"][48:]

    def memory(key):
        return torch.from_numpy(calibrate[name + "_" + key][family - 6])

    def reader(fields):
        return cap.old.adapter.TwoWrites(net, name, fields, meta)

    # One pass per intervention variant. Ordinary questions are repeated
    # unmodified in this batch to check routing and interference.
    rows = np.arange(384).reshape(96, 2, 2)[48:, 0].ravel()
    shift = result["shift"]
    prompts = np.concatenate([held.ravel(), held.ravel(), a["ordinary"].ravel()])
    full = np.concatenate(
        [shift.reshape(192, -1), np.zeros_like(shift[0].reshape(96, -1)[:48])]
    )
    check, u = cap.capture(net, tok, name, prompts, full)
    if check["depth"] != meta["depth"] or check["question"] != meta["question"]:
        raise ValueError("Changed layer or alphabet")
    middle = np.vstack([v["middle"][rows]] * 2 + [v["middle"][-48:]])
    np.testing.assert_allclose(u["middle"], middle + full, rtol=1e-4, atol=0.001)
    active = paired(u, slice(0, 96))
    original = paired(v, rows)
    unprojected = paired(u, slice(96, 192))
    ordinary = reader(paired(u, slice(192, None)))
    control = ordinary.read(ordinary.x)[1].numpy()
    prior = v["logits"][-48:].reshape(24, 2, 2)
    if not np.array_equal(control.argmax(-1), prior.argmax(-1)):
        raise ValueError("Ordinary answer changed")
    general = float(np.max(abs(control - prior)))
    if general > 0.001:
        raise ArithmeticError("Ordinary score changed")
    result["ordinary"] = control
    result["liveMiddle"] = u["middle"][:192].reshape(2, 48, 2, -1)
    for key in cap.old.FIELDS:
        result["written_" + key] = np.stack([active[key], unprojected[key]])
    stats = []
    groups = []
    for j, seed in enumerate((627103, 627104)):
        d = torch.from_numpy(params["directions"][j])
        trust = torch.from_numpy(b["probability"][j, 0])
        group = []
        for arm, source in enumerate((active, original, unprojected)):
            w = reader(source)
            base, y, h, z, limit = tail.evaluate(
                net,
                name,
                w,
                torch.zeros_like(w.r),
                memory("sign"),
                memory("scale"),
                trust,
                d,
            )
            gap = float((base - w.raw).abs().max())
            if not np.isfinite([gap, limit]).all() or gap > 0.001 or limit > 0.10001:
                raise ValueError("Tail replay", gap, limit)
            rec = {"arm": arm, "seed": seed, "gap": gap, "ratio": limit}
            if arm == 0:
                hist = (3, 60)[j]
                rec["live"] = validate_live(
                    net,
                    tok,
                    held,
                    meta["depth"],
                    w,
                    shift[0],
                    z[:, :, hist],
                    d,
                    y[:, :, hist].numpy(),
                    family,
                )
            stats.append(rec)
            group.append(
                {"base": base.numpy(), "logits": y.numpy(), "hidden": h.numpy()}
            )
            print(name, rec, perf_counter() - started, flush=True)
        groups.append({k: np.stack([r[k] for r in group]) for k in group[0]})
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Weight changes")
    result.update({k: np.stack([g[k] for g in groups]) for k in groups[0]})
    io.save(
        dest,
        {
            "run": n + 2,
            "name": name,
            "registration": cap.REG,
            "lock": LOCK,
            "revision": rev,
            "mapped": mapped,
            "seconds": perf_counter() - started,
            "generalGap": general,
            "details": stats,
            "sources": [PINS[i] for i in (6293, n, n - 31, 6286, 6274)],
            "arms": ARMS,
            "layout": "Shift and written activations for projected and unprojected, by held notice and order. Final scores by seed, arm, notice, linkage, history, display and choice. Hidden sample for every eighth notice and history zero. Dot features for all development and held rows.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
