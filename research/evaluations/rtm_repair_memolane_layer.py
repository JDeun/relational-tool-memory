"""Capture or replace earlier residual slots during a full decoder forward."""

import torch


def _rows(x, positions):
    batch, length = x.shape
    if (
        not isinstance(positions, torch.Tensor)
        or positions.dtype != torch.long
        or positions.device != x.device
        or positions.ndim != 2
        or positions.shape[0] != batch
        or not 0 < positions.shape[1] < length
    ):
        raise ValueError("Expected a nonempty long position matrix on the input device")
    ordered = positions.sort(dim=1).values
    if (
        (ordered[:, 0] < 0)
        | (ordered[:, -1] >= length - 1)
        | (ordered[:, 1:] == ordered[:, :-1]).any(dim=1)
    ).any():
        raise ValueError(
            "Slots must be distinct in each row and precede the last token"
        )
    return torch.arange(batch, device=x.device)[:, None]


@torch.no_grad()
def _forward(net, x, block, positions, values, *, read):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.numel():
        raise ValueError("Expected a nonempty batch of token sequences")

    def run():
        output = net(input_ids=x, use_cache=False, logits_to_keep=1)
        return output.logits[:, -1, :]

    if not read and block is None and positions is None and values is None:
        return run()
    if block is None or (not read and not isinstance(values, torch.Tensor)):
        raise ValueError("Supply block, positions and replacement values together")
    rows = _rows(x, positions)
    calls = 0
    selected = None

    def hook(module, args, kwargs):
        nonlocal calls, selected
        calls += 1
        if calls != 1:
            raise ValueError("Repeated decoder hook")
        h = args[0] if args else kwargs.get("hidden_states")
        if (
            not isinstance(h, torch.Tensor)
            or not h.is_floating_point()
            or h.ndim != 3
            or h.shape[:2] != x.shape
            or h.device != x.device
        ):
            raise ValueError("Expected residuals aligned with the input batch")
        if read:
            selected = h[rows, positions]
            return None
        if (
            values.shape != (*positions.shape, h.shape[-1])
            or values.dtype != h.dtype
            or values.device != h.device
        ):
            raise ValueError("Replacement shape, dtype or device mismatch")
        edited = h.clone()
        edited[rows, positions] = values
        if args:
            return (edited, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": edited}

    with block.register_forward_pre_hook(hook, with_kwargs=True):
        result = run()
    if calls != 1:
        raise ValueError("Expected exactly one decoder hook")
    return selected if read else result


def logits(net, x, block=None, positions=None, values=None):
    """Return the last token's full vocabulary logits, optionally after replacement."""
    return _forward(net, x, block, positions, values, read=False)


def capture(net, x, block, positions):
    """Return native inputs at ordered slots, preserving residual dtype and device."""
    return _forward(net, x, block, positions, None, read=True)
