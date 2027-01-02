"""Last-query Dory attention over two signed memory slots and the query itself."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def forward(net, x, history, q):
    """Return layer 12 and 13 endpoints for eight independent rows, positive slot first."""
    c = net.c
    if c["n_input_layers"] <= 13 or tuple(c["layer_types"][12:14]) != (
        "full_attention",
        "mlp",
    ):
        raise ValueError("Expected unconditioned Dory attention and MLP at 12 and 13")
    width = c["hidden_size"]
    weight = net.w["model.layers.12.norm.weight"]
    for tensor, shape in ((x, (8, width)), (history, (8, 2, width)), (q, (8,))):
        if (
            not torch.is_tensor(tensor)
            or tensor.shape != shape
            or tensor.device != weight.device
            or tensor.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Invalid Dory slot input")
    if x.dtype != weight.dtype or history.dtype != x.dtype or not (q.abs() <= 1).all():
        raise ValueError("Incompatible states or signed signal outside [-1, 1]")
    q = q.to(dtype=x.dtype)
    # Flatten all projections to avoid invoking packed prefill code on the slot axis.
    states = torch.cat((history, x[:, None]), dim=1).reshape(24, width)
    u = net.norm(states) * weight
    path = "model.layers.12.mixer."
    d = c["head_dim"]
    reps = c["num_attention_heads"] // c["num_key_value_heads"]
    query = net.linear(path + "q_proj", u[2::3]).reshape(8, -1, 1, d)

    def memory(tag):
        y = net.linear(path + tag + "_proj", u).reshape(8, 3, -1, d)
        return y.transpose(1, 2).repeat_interleave(reps, dim=1)

    # This sole query is last. A triangular 1x3 mask would hide self and slot two.
    bias = torch.stack((torch.log1p(q), torch.log1p(-q), torch.zeros_like(q)), dim=1)
    out = F.scaled_dot_product_attention(
        query, memory("k"), memory("v"), attn_mask=bias[:, None, None, :]
    )
    state12 = x + net.linear(path + "o_proj", out.reshape(8, -1))
    u = net.norm(state12) * net.w["model.layers.13.norm.weight"]
    path = "model.layers.13.mixer."
    hidden = F.relu(net.linear(path + "up_proj", u)).square()
    return state12, state12 + net.linear(path + "down_proj", hidden)
