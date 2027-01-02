"""Within-tool paired memories excluding both settings of the query context."""

import torch


def _check(tensor, shape, dtype):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.dtype != dtype
        or tuple(tensor.shape) != shape
    ):
        raise ValueError(f"Expected a dense {dtype} tensor of shape {shape}")


def build(z, y, contexts, *, edit=False):
    """Flatten tool, context, language, setting; retain the five other contexts.

    The first outcome in each memory is for the queried setting. The edit
    always changes actual setting zero, independent of this relative order.
    """
    _check(z, (8, 6, 2, 2, 12), torch.float64)
    _check(y, (8, 6, 2), torch.bool)
    _check(contexts, (8, 6), torch.int64)
    if type(edit) is not bool or z.device != y.device or z.device != contexts.device:
        raise ValueError("Expected a Boolean edit flag and a shared device")
    if not torch.isfinite(z).all():
        raise ValueError("Expected finite projected states")
    if (
        (contexts[:, 0] < 0).any()
        or (contexts[:, -1] > 7).any()
        or (contexts[:, 1:] <= contexts[:, :-1]).any()
    ):
        raise ValueError("Expected strictly ascending three-bit context IDs")

    # Explicit row indices preserve the input order even for noncontiguous z.
    row = torch.arange(192, device=z.device)[:, None]
    tool = row // 24
    query = row // 4 % 6
    language = row // 2 % 2
    setting = row % 2
    slots = torch.arange(5, device=z.device)
    other = slots + (slots >= query).long()
    delta = contexts[tool, query] ^ contexts[tool, other]
    masks = contexts.new_tensor([4, 2, 1])
    match = (delta[..., None] & masks) == 0
    labels = torch.stack((y[tool, other, setting], y[tool, other, 1 - setting]), dim=-1)
    if edit:
        labels[row[:, 0], 0, setting[:, 0]] ^= True
    return {
        "x": z.reshape(192, 12),
        "keys": z[tool, other, language, setting],
        "opposite": z[tool, other, language, 1 - setting],
        "bits": match.to(z.dtype) * 2 - 1,
        "signs": labels.to(z.dtype) * 2 - 1,
    }
