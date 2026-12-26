"""Two learned role scores at the write site. No branch sees another request."""

import torch
from rtm_repair_memoplaceone_layer import _hidden, _write
from torch.nn.functional import normalize


def pool(h, bounds):
    """Read both directive spans, their final tokens and the action query."""
    if bounds.shape != (len(h), 3) or not (
        (bounds[:, 1:] > bounds[:, :-1]).all()
        and (bounds[:, 0] >= 0).all()
        and (bounds[:, 2] < h.shape[1]).all()
    ):
        raise ValueError("Expected distinct nonempty directives before the query")
    pos = torch.arange(h.shape[1], device=h.device)[None, None, :]
    use = (bounds[:, :2, None] <= pos) & (pos < bounds[:, 1:, None])
    mean = (h[:, None].float() * use[..., None]).sum(2) / use.sum(2, keepdim=True)
    end = h[torch.arange(len(h), device=h.device)[:, None], bounds[:, 1:] - 1]
    return {"Mean": mean, "End": end.float(), "Query": h[:, -1].float().clone()}


def unit(x):
    return normalize(x.double(), dim=-1)


def difference(mean):
    a, b = unit(mean).unbind(1)
    return a - b


class Binding(torch.nn.Module):
    def __init__(self, train, labels):
        super().__init__()
        x = difference(train["Mean"])
        ref = unit(train["Query"])
        center = unit(ref.mean(0))
        gram = x @ x.T
        coef = torch.linalg.solve(
            gram + 0.01 * torch.eye(len(x), device=x.device, dtype=x.dtype),
            labels.double(),
        )
        self.register_buffer("directions", x.T @ coef)
        self.register_buffer("center", center)
        self.register_buffer("threshold", 2 * (ref @ center).min() - 1)

    def forward(self, obs):
        score = difference(obs["Mean"]) @ self.directions
        cosine = unit(obs["Query"]) @ self.center
        return score, cosine, (score.prod(1) > 0) & (cosine >= self.threshold)


def gated_forward(net, block, writer, gate, ids, x, bounds):
    """Decide and apply the actual internal edit in the same model call."""
    readings = []

    def apply(_, args, kwargs):
        if readings:
            raise RuntimeError("More than one write")
        h = _hidden(args, kwargs)
        score, cosine, allow = gate(pool(h, bounds))
        delta = writer(h[:, -1], x, "slot").sum(1)
        readings.append((score, cosine, allow))
        return _write(args, kwargs, h, torch.where(allow[:, None], delta, 0.0))

    with block.register_forward_pre_hook(apply, with_kwargs=True):
        logits = (
            net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        )
    return logits, readings[0]
