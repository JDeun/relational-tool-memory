"""R9088. A single local least-squares update through the frozen Qwen block."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaygradwrite_data as data
import rtm_repair_memodaygradwrite_fit as fit
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodayreroute_run import prefix, readout
from rtm_repair_memodaytenantflip_layer import Memory


def edit_sequence(h, row, col, unit, amount):
    edited = h.clone()
    edited[row, col] = h[row, col] + amount[:, None] * unit
    return edited


def intervention(block, h, kwargs, row, col, unit, amount, head, lang):
    z = block(edit_sequence(h, row, col, unit, amount), **kwargs)
    return readout(z[row, col], head, lang)


def registered_edit(row, col, unit, amount):
    def change(h):
        return edit_sequence(h, row, col, unit, amount)

    return change


@torch.no_grad()
def evaluate(net, tok, obs, head, mem, step=None):
    training = step is None
    prefix_key = "train_" if training else ""
    block = net.model.language_model.layers[17]
    if block.block_type != "linear_attention" or layer.depth(net)[2] != 18:
        raise ValueError("Wrong causal block")
    row = torch.arange(8)
    jac = torch.empty(2, 64, 4)
    actual = torch.empty(2, 64, 4)
    adapted = torch.empty_like(actual)
    base = torch.empty(64, 4)
    fb = torch.empty(64, 4, 2)
    state = torch.empty(64, 4, 1024)
    finite = []
    checks = []
    latency = np.zeros((32, 3))
    for b in range(32):
        start = perf_counter()
        sl = slice(2 * b, 2 * b + 2)
        slots = torch.arange(2 * b, 2 * b + 2).repeat_interleave(4)
        lang = slots % 2
        ids = [
            layer.prompt(tok, j, obs[prefix_key + "questions"][j], r)
            for j in range(2 * b, 2 * b + 2)
            for r in obs[prefix_key + "reports"][j]
        ]
        col = torch.tensor([len(t) - 1 for t in ids])
        plain, h, kwargs = prefix(net, ids, block)
        base[sl] = readout(plain, head, lang).reshape(2, 4)
        x = h[row, col]
        if not torch.equal(mem(x), x):
            raise ValueError("Unbound input changed")
        state[sl] = x.view(2, 4, -1)
        current = mem.read(x, lang)
        fb[sl] = current.view(2, 4, 2)
        unit = mem.unit[lang]
        latency[b, 0] = perf_counter() - start
        if not training:
            z = (x.double() - torch.from_numpy(obs["loc"])[lang]) / torch.from_numpy(
                obs["sd"]
            )[lang]
            z = torch.cat([z, z.new_full((8, 1), 10)], dim=1)
            updates = torch.bmm(step[lang], z[:, :, None]).squeeze(-1)
        for k, s in enumerate((-1, 1)):
            amount = s * current[:, 0] - current[:, 1]
            tic = perf_counter()
            if training:
                with torch.enable_grad():
                    amount = amount.detach().requires_grad_()
                    scalar = intervention(
                        block, h, kwargs, row, col, unit, amount, head, lang
                    )
                    grad = torch.autograd.grad(scalar.sum(), amount)[0]
                jac[k, sl] = grad.view(2, 4)
                actual[k, sl] = scalar.detach().reshape(2, 4)
                latency[b, 1] += perf_counter() - tic
                if b == 0:
                    args = (block, h, kwargs, row, col, unit)
                    plus = intervention(*args, amount + 0.01, head, lang)
                    minus = intervention(*args, amount - 0.01, head, lang)
                    finite.append(((plus - minus) / 0.02).numpy())
            else:
                value = intervention(
                    block, h, kwargs, row, col, unit, amount, head, lang
                )
                actual[k, sl] = value.reshape(2, 4)
                latency[b, 1] += perf_counter() - tic
                tic = perf_counter()
                revised = (amount.double() + s * updates[:, 0] - updates[:, 1]).float()
                value = intervention(
                    block, h, kwargs, row, col, unit, revised, head, lang
                )
                adapted[k, sl] = value.reshape(2, 4)
                latency[b, 2] += perf_counter() - tic
                if b == 0:
                    for a, expected in (
                        (amount, actual[k, sl]),
                        (revised, adapted[k, sl]),
                    ):
                        whole, _, _ = prefix(
                            net, ids, block, registered_edit(row, col, unit, a)
                        )
                        err = (
                            (readout(whole, head, lang).reshape(2, 4) - expected)
                            .abs()
                            .max()
                            .item()
                        )
                        checks.append(err)
                        if err != 0:
                            raise ValueError("Full-path mismatch")
        if b % 8 == 7:
            print(
                "train" if training else "held out",
                b + 1,
                latency[: b + 1].sum(0),
                flush=True,
            )
    result = {
        "base": base.numpy(),
        "fb": fb.numpy(),
        "states": state.numpy(),
        "initial": actual.numpy(),
        "latency": latency,
    }
    if training:
        return result | {
            "jac": jac.numpy(),
            "numeric": np.array(finite).reshape(2, 2, 4),
        }
    return result | {"adapted": adapted.numpy(), "checks": np.asarray(checks)}


def capture(net, tok, obs, ep):
    head = layer.Reader({k: obs[k] for k in ("mean", "scale", "coef")}, "cpu")
    mem = Memory(obs)
    train = evaluate(net, tok, obs, head, mem)
    start = perf_counter()
    trained = fit.solve(obs, train["states"], train["initial"], train["jac"])
    inner_seconds = perf_counter() - start
    start = perf_counter()
    ext = train["base"] + fit.initial(train["fb"])
    direct = fit.solve(obs, train["states"], ext, np.ones_like(ext))
    outer_seconds = perf_counter() - start
    # The test reader sees the two possible sign-specific edits exactly once.
    memory = []
    for right in ep["right"]:
        mem.update(torch.from_numpy(ep["left"]), torch.from_numpy(right))
        memory.append(mem.relation.clone().numpy())
    test = evaluate(net, tok, obs, head, mem, torch.from_numpy(trained))
    return (
        {"train_" + key: v for key, v in train.items()}
        | test
        | {
            "step": trained,
            "control": direct,
            "direction": np.stack(memory),
            "solveSeconds": np.array([inner_seconds, outer_seconds]),
        }
    )


def main(path, root, dest):
    out = Path(dest) / data.file(9088, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs, ep = [
        data.io.load(Path(root) / data.file(n, k).name, data.PINS[n])
        for n, k in ((9086, "data"), (9087, "extra"))
    ]
    torch.set_num_threads(4)
    start = perf_counter()
    net, tok = q.load_checkpoint(Path(path))
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, obs, ep)
    if versions != [p._version for p in net.parameters()] or any(
        not np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Parameters changed or invalid measurement")
    data.io.save(
        out,
        {
            "run": 9088,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9086, 9087)],
            "name": "qwen",
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "device": "cpu",
            "layout": "Sign - then +. Train gradients for the initial edit and actual readouts, numerical derivative on first batch. Solve and evaluate two projections independently. Timers in seconds (prefix, initial with backward on train, revised). Full model unchanged.",
        },
        raw,
    )


if __name__ == "__main__":
    name, path, root, dest = sys.argv[1:]
    if name != "qwen":
        raise ValueError("Expected Qwen")
    main(path, root, dest)
