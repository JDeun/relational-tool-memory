"""R9622-23. Physical FFN intervention and synchronized time for all matched routes."""

from contextlib import contextmanager

import numpy as np
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodaymixgain_fit as mix
import torch
from rtm_repair_memodayboost_layer import fixed
from rtm_repair_memodaycausewrite_core import evaluate, shift
from rtm_repair_memodaycausewrite_plan import plan
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixcost_layer import classify, hints
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict, read

OLDER = (0, 3, 4, 5, 6, 7)


@contextmanager
def write(block, gemma, pos, s, head, weights):
    if pos is None:
        yield
        return
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    post = block.post_feedforward_layernorm if gemma else block.mlp
    state = []

    def before(module, args):
        rows = args[0][pos]
        delta = shift(rows[:, None], s, head, weights)[0][0, 0]
        state.append(delta)
        updated = args[0].clone()
        updated[pos] = rows + delta
        return (updated, *args[1:])

    def after(module, args, out):
        if len(state) != 1 or state[0] is None:
            raise RuntimeError("Invalid residual hook")
        updated = out.clone()
        updated[pos] = out[pos] + state.pop()
        state.append(None)
        return updated

    with norm.register_forward_pre_hook(before), post.register_forward_hook(after):
        yield
    if len(state) != 1 or state[0] is not None:
        raise RuntimeError("Missing physical write")


def legacy(block, gemma, x, z, levels, head, prior, signal):
    old, detector, reader, params = prior
    p, level = classify(x[:, 0], signal, detector, reader, params)
    strength = levels * level.view(1, 1, 16, 1)
    scores = []
    for arm in OLDER:
        val, _, rows = read(
            block, gemma, arm, x, z, strength, head, old[{3: 1, 4: 2}.get(arm, 0)]
        )
        scores.append(val[:, 0])
        if arm == 0:
            moved = rows[:, 0]
    return {
        "prob": p,
        "level": level,
        "legacy": torch.stack(scores),
        "legacyMoved": moved,
    }


def aligned(block, gemma, through, net, main, head, banks, levels, prior, signal):
    ids, pos = main
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos][:, None], zfull[pos][:, None]
    out = {
        "x": x[:, 0],
        "z": z[:, 0],
        **legacy(block, gemma, x, z, levels, head, prior, signal),
    }
    all_scores, errors, moved, changes = [], [], [], []
    for weights in banks:
        delta, _ = shift(x, levels, head, weights[0])
        changes.append(delta[:, 0])
        actual_states = []
        checks = []
        for k in range(3):
            with write(block, gemma, pos, levels[k : k + 1], head, weights[0]):
                actual = through(net, ids)[-1]
            approx = apply_ffn(block, gemma, x + delta[k])
            diff = (actual - zfull).abs()
            neutral = diff.max() if k == 1 else diff.new_zeros(())
            diff[pos] = 0
            target = actual[pos]
            checks.append(
                torch.stack(((target - approx[:, 0]).abs().max(), diff.max(), neutral))
            )
            actual_states.append(target.mean(0))
        states = [torch.stack(actual_states)]
        scores = [predict(states[0], head, "avgZ")]
        for arm in range(1, 10):
            val, _, rows = evaluate(
                block, gemma, arm, x, z, levels, head, weights[{3: 1, 4: 2}.get(arm, 0)]
            )
            scores.append(val[:, 0])
            if arm in (1, 8, 9):
                states.append(rows[:, 0])
        all_scores.append(torch.stack(scores))
        errors.append(torch.stack(checks))
        moved.append(torch.stack(states))
    out.update(
        pred=torch.stack(all_scores),
        errors=torch.stack(errors),
        moved=torch.stack(moved),
        change=torch.stack(changes),
    )
    return {k: v.cpu().numpy() for k, v in out.items()}


def decide(net, block, gemma, main, arm, cause, s, head, banks, bank, ctx, prior):
    x = early(net, block, gemma, *main, "avgX")[:, None]
    if arm in (14, 15, 16):
        old, detector, reader, params = prior
        _, level = classify(
            x[:, 0], hints(bank, ctx, x.device), detector, reader, params
        )
        strength = s * level.view(1, 1, 16, 1)
        z = apply_ffn(block, gemma, x) if arm == 16 else None
        result = read(
            block, gemma, OLDER[arm - 14], x, z, strength, head, old[arm - 14]
        )[0]
    else:
        route, index = (0, 2) if arm == 10 else (arm, cause)
        z = apply_ffn(block, gemma, x) if route in (2, 4, 6, 7) else None
        weights = banks[index][{3: 1, 4: 2}.get(route, 0)]
        result = evaluate(block, gemma, route, x, z, s, head, weights)[0]
    return result[0, 0]


def benchmark(net, tok, block, gemma, bank, head, banks, levels, prior):
    schedule = plan()
    size = len(m.TIMED)
    scores = np.empty((32, size, 16), np.float32)
    ns = np.empty((32, size, 3), np.int64)
    base = np.empty((32, size), np.int64)
    lengths = []
    for site, row in enumerate(schedule["order"]):
        ctx = site % 16
        main = setup(tok, bank, ctx)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        k = int(schedule["tick"][site])
        selected = int(schedule["cause"][site])
        args = (selected, levels[k : k + 1], head, banks, bank, ctx, prior)
        if site == 0:
            for path in m.TIMED:
                decide(net, block, gemma, main, path, *args)
        for a in row:
            j = int(a)
            torch.cuda.synchronize()
            base[site, j] = torch.cuda.memory_allocated()
            value, ns[site, j] = timed(
                decide, net, block, gemma, main, m.TIMED[j], *args
            )
            scores[site, j] = value.cpu().numpy()
            del value
        if site % 4 == 3:
            exclusive()
            print("Sites", site + 1, flush=True)
    return {
        "scores": scores,
        "ns": ns,
        "base": base,
        "timedLengths": np.asarray(lengths),
        **schedule,
    }


def merge(groups):
    out = {}
    for key in groups[0]:
        values = [row[key] for row in groups]
        if key in ("prob", "level", "errors"):
            out[key] = np.stack(values)
        elif key in ("pred", "legacy"):
            out[key] = np.stack(values, axis=-2)
        else:
            a = np.stack(values, axis=-3)
            out[key] = a.reshape(*a.shape[:-3], 64, 4, a.shape[-1])
    return out


def capture(net, tok, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    i = int(gemma)
    block = net.model.language_model.layers[16]
    bank = m.read(9617)
    base = heads(m.previous.pair.read(9486), i)
    head = coefficients(base, "cuda")
    reader = detector_params(
        {k: v for k, v in base.items() if k.startswith("avgX_")}, "cuda"
    )
    detector = detector_params(heads(m.previous.read(9590), i), "cuda")
    model = mix.read(9598)
    params = detector_params(
        {k: model[k][i] for k in ("loc", "sd", "w", "bias")}, "cuda"
    )
    old = m.previous.writer.read(9553 + i)
    legacy_weights = fixed(
        [[torch.from_numpy(old[k][j]).cuda() for k in "ABVU"] for j in range(3)]
    )
    prior = (legacy_weights, detector, reader, params)
    trained = m.read(9620 + i)
    banks = [
        [[torch.from_numpy(trained[k][c, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for c in range(3)
    ]
    levels = torch.arange(-1.0, 2.0, device="cuda").view(3, 1, 1, 1)
    groups, lengths = [], []
    for j in range(16):
        main = setup(tok, bank, j)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        groups.append(
            aligned(
                block,
                gemma,
                (gem if gemma else qwen).through,
                net,
                main,
                head,
                banks,
                levels,
                prior,
                hints(bank, j, "cuda"),
            )
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del main
    out = merge(groups)
    unbound = []
    for text, _, _ in GENERAL:
        tokens = torch.tensor(
            [tok(text, add_special_tokens=True).input_ids], device="cuda"
        )
        kwargs = {"input_ids": tokens, "use_cache": False, "logits_to_keep": 1}
        logits = net(**kwargs).logits[0, -1]
        with write(block, gemma, None, levels[-1:], head, banks[0][0]):
            same = net(**kwargs).logits[0, -1]
        unbound.append(
            torch.stack([(logits - same).abs().max(), logits.argmax(), same.argmax()])
            .cpu()
            .numpy()
        )
    del tokens, kwargs, logits, same
    out.update(lengths=np.asarray(lengths), unbound=np.stack(unbound))
    out.update(benchmark(net, tok, block, gemma, bank, head, banks, levels, prior))
    return out
