"""Counterfactual intervention at a fixed residual stream, before eight more blocks."""

import torch

ARMS = ("copy", "aligned", "swap", "slot")


def exchange(receiver, donor, matrix, permutation):
    """Projection in float64, returning four copies in the residual's actual dtype."""
    if sorted(permutation) != list(range(len(permutation))) or len(permutation) != len(
        matrix
    ):
        raise ValueError("invalid candidate correspondence")
    m = matrix.double()
    a, b = receiver.double(), donor.double()
    b = b * torch.linalg.vector_norm(a) / torch.linalg.vector_norm(b).clamp_min(1e-20)
    d = m[:-1] - m[-1]
    inv = torch.linalg.pinv(d)

    def change(scores):
        delta = (scores[:-1] - scores[-1]) - d @ a
        return inv @ delta

    peer = m @ b
    dx = change(peer[permutation])
    return torch.stack((a, a + 0.5 * dx, a + dx, a + 0.5 * change(peer))).to(
        receiver.dtype
    )


def transport(hidden, entries, head, norm):
    result = []
    matrix = head * norm
    for i, info in enumerate(entries):
        j = i ^ 1
        own = info["order"]
        other = entries[j]["order"]
        assert info["row"] == entries[j]["row"] and len(own) == len(other)
        perm = [other.index(k) for k in own]
        result.append(exchange(hidden[i], hidden[j], matrix[: len(own)], perm))
    return torch.stack(result)


def branch(x, ends, variants):
    # Every added query sees just the unmodified prefix and itself.
    b, t, _ = x.shape
    v = variants.shape[1]
    total = t + v
    positions = torch.arange(t)[None, :].expand(b, -1)
    pos = torch.cat((positions, ends[:, None].expand(-1, v)), dim=1)
    mask = torch.ones((total, total), dtype=torch.bool).tril().expand(b, -1, -1).clone()
    mask[:, t:, t:] = torch.eye(v, dtype=torch.bool)
    mask[:, t:, :t] = torch.arange(t)[None, None, :] < ends[:, None, None]
    return torch.cat((x, variants), dim=1), pos, mask[:, None]
