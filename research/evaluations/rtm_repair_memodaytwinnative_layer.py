"""Translate both answer rows by the same memory-conditioned difference."""

from contextlib import contextmanager
from time import perf_counter_ns, process_time_ns

import numpy as np
import torch


def translate(pair, level):
    if pair.ndim != 3 or pair.shape[0] != 2 or level not in range(9):
        raise ValueError("Two aligned rows and a confidence tick are required")
    return (level / 8 - 0.5) * (pair[0] - pair[1])


@contextmanager
def shift(block, gemma, positions, arm, level):
    if positions is None or arm == 2:
        yield
        return
    if arm not in (0, 1):
        raise ValueError("Expected pre- or post-block intervention")
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    post = block.post_feedforward_layernorm if gemma else block.mlp
    state = []

    def before(module, args):
        x = args[0]
        endpoints = x[positions]
        if arm == 0:
            delta = translate(endpoints, level)
            state.append(delta)
            changed = x.clone()
            changed[positions] = endpoints + delta
            return (changed, *args[1:])
        state.append(endpoints)

    def after(module, args, out):
        if len(state) != 1:
            raise RuntimeError("Missing residual")
        delta = state.pop()
        if arm == 1:
            delta = translate(delta + out[positions], level)
        changed = out.clone()
        changed[positions] = out[positions] + delta
        state.append(None)
        return changed

    with norm.register_forward_pre_hook(before), post.register_forward_hook(after):
        yield
    if len(state) != 1 or state[0] is not None:
        raise RuntimeError("Incomplete residual transfer")


def setup(tok, bank, i):
    from rtm_repair_memodayfocuspair_train import indices, inputs

    ids, end = inputs(tok, bank, "", i * 4)
    idx = indices(torch.from_numpy(bank["index"][4 * i : 4 * i + 4])).flatten()
    ids = ids[idx].cuda()
    end = end[idx].reshape(2, 16).cuda()
    row = torch.arange(32, device="cuda").view(2, 16)
    return ids, (row, end)


def native(net, block, gemma, ids, positions, arm, level, tokens):
    # Read exactly the 32 true answer positions. Never score the right padding.
    def gather(module, args):
        h = args[0]
        if h.shape[:2] != ids.shape:
            raise ValueError("Truncated final hidden sequence")
        return (h[positions].reshape(32, 1, -1), *args[1:])

    with (
        shift(block, gemma, positions, arm, level),
        net.get_output_embeddings().register_forward_pre_hook(gather),
    ):
        scores = net(input_ids=ids, use_cache=False, logits_to_keep=0).logits
    return scores[:, 0, tokens].reshape(2, 16, 2)


def controls(net, block, gemma, ids, positions, core):
    before = core.through(net, ids)
    x, z = before[-2:]
    pair = x[positions]
    ep = z[positions]
    errors = []
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    for arm in (0, 1):
        for level in (0, 3, 4, 8):
            with shift(block, gemma, positions, arm, level):
                out = core.through(net, ids)[-1]
            ref = pair if arm == 0 else ep
            target = ref + (level / 8 - 0.5) * (ref[0] - ref[1])
            if arm == 0:
                update = block.mlp(norm(target))
                target = target + (
                    block.post_feedforward_layernorm(update) if gemma else update
                )
            delta = (out - z).abs()
            delta[positions] = 0
            errors.append(
                torch.stack([(out[positions] - target).abs().max(), delta.max()])
            )
    return torch.stack(errors), pair, ep


def capture(net, tok, bank, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodayfocusgpu_measure import exclusive
    from rtm_repair_memodaypacked_layer import GENERAL

    block = net.model.language_model.layers[16]
    token_ids = [tok.encode(word, add_special_tokens=False) for word in (" Yes", " No")]
    if list(map(len, token_ids)) != [1, 1] or token_ids[0] == token_ids[1]:
        raise ValueError("Expected distinct single tokens")
    tokens = torch.tensor(token_ids, device="cuda").flatten()
    rng = np.random.default_rng(945801)
    order = np.stack([rng.permutation(27) for _ in range(16)])
    ns = np.empty((16, 9, 3, 3), np.int64)
    logits = np.empty((16, 9, 3, 2, 16, 2), np.float32)
    x, z, errors, lengths = [], [], [], []
    for i, row in enumerate(order):
        ids, positions = setup(tok, bank, i)
        lengths.append([int(positions[1].sum()) + 32, ids.numel()])
        error, a, b = controls(
            net, block, gemma, ids, positions, gem if gemma else qwen
        )
        x.append(a.cpu().numpy())
        z.append(b.cpu().numpy())
        errors.append(error.cpu().numpy())
        if i == 0:
            for arm in (0, 1, 2):
                native(net, block, gemma, ids, positions, arm, 3, tokens)
        for entry in row:
            level, arm = divmod(int(entry), 3)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            cpu = process_time_ns()
            start = perf_counter_ns()
            scores = native(net, block, gemma, ids, positions, arm, level, tokens)
            torch.cuda.synchronize()
            wall = perf_counter_ns() - start
            used = process_time_ns() - cpu
            ns[i, level, arm] = (wall, used, torch.cuda.max_memory_allocated() - base)
            logits[i, level, arm] = scores.cpu().numpy()
            del scores
        if i % 4 == 3:
            print("Contexts", i + 1, flush=True)
            exclusive()
    unbound = []
    for text, _, _ in GENERAL:
        ids = torch.tensor(
            [tok(text, add_special_tokens=True).input_ids], device="cuda"
        )
        kwargs = {"input_ids": ids, "use_cache": False, "logits_to_keep": 1}
        base = net(**kwargs).logits[0, -1]
        with shift(block, gemma, None, 0, 8):
            same = net(**kwargs).logits[0, -1]
        unbound.append(
            torch.stack([(base - same).abs().max(), base.argmax(), same.argmax()])
            .cpu()
            .numpy()
        )
    return {
        "tokens": tokens.cpu().numpy(),
        "lengths": np.array(lengths),
        "order": order,
        "logits": logits,
        "ns": ns,
        "errors": np.stack(errors),
        "unbound": np.stack(unbound),
        "x": np.stack(x, axis=1).reshape(2, 64, 4, -1),
        "z": np.stack(z, axis=1).reshape(2, 64, 4, -1),
    }
