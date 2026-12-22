"""R8239. Use one shared query site and write one token at either destination."""

from contextlib import ExitStack, contextmanager

import torch


def _hidden(args, kwargs):
    h = args[0] if args else kwargs.get("hidden_states", kwargs.get("input"))
    if not torch.is_tensor(h) or h.ndim != 3 or h.shape[1] < 1:
        raise ValueError("Expected a nonempty sequence of hidden states")
    return h


def _write(args, kwargs, h, change):
    if change.shape != h[:, -1].shape:
        raise ValueError("Memory and destination widths or batch sizes differ")
    original = h[:, -1].float()
    rms = original.square().mean(dim=-1, keepdim=True).sqrt()
    updated = h.clone()
    updated[:, -1] = (original + 0.3 * rms * change).to(h.dtype)
    if args:
        return (updated, *args[1:]), kwargs
    key = "hidden_states" if "hidden_states" in kwargs else "input"
    return args, {**kwargs, key: updated}


@contextmanager
def place(net, block, memory, x, arm, observer=None):
    """Query once at the decoder block and retain the write's computation graph."""
    external = arm == "external"
    change = None
    written = False

    def query_hook(_, args, kwargs):
        nonlocal change, written
        if change is not None:
            raise ValueError("Repeated decoder query")
        h = _hidden(args, kwargs)
        query = h[:, -1]
        if observer is not None:
            observer(query.detach())
        slots = memory(query, x, arm)
        if (
            slots.ndim != 3
            or slots.shape[0] != len(h)
            or slots.shape[-1] != h.shape[-1]
        ):
            raise ValueError("Expected memory slots with the decoder batch and width")
        change = slots.sum(dim=1)
        if external:
            return None
        written = True
        return _write(args, kwargs, h, change)

    def output_hook(_, args, kwargs):
        nonlocal written
        if change is None or written:
            raise ValueError("Expected one output write after the decoder query")
        written = True
        return _write(args, kwargs, _hidden(args, kwargs), change)

    with ExitStack() as stack:
        stack.enter_context(
            block.register_forward_pre_hook(query_hook, with_kwargs=True)
        )
        if external:
            stack.enter_context(
                net.lm_head.register_forward_pre_hook(output_hook, with_kwargs=True)
            )
        yield
    if not written:
        raise ValueError("Missing memory intervention")
