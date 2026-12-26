"""Full-sequence, scalar-time Dory oracle for the synthetic block-43 read."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_model import Dory, recurrent


def _displacement(h, heads):
    """Independently form the relation features and the signed pair budget."""
    relation, theta, direction, _, _ = heads

    def normalized(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    left, right = h[::2], h[1::2]
    n1, n2 = left.norm(dim=1), right.norm(dim=1)
    distance = (left - right).abs()
    ratio = 4 * distance.norm(dim=1) / (n1 + n2).clamp_min(1e-12)
    phi = torch.cat(
        (
            normalized(left + right),
            normalized(distance),
            ratio[:, None],
            torch.ones_like(ratio[:, None]),
        ),
        dim=1,
    )
    raw = phi @ relation
    orientation = normalized(h) @ theta[:-1] + theta[-1]
    gains = torch.where(raw.abs() < 0.25, 4 * raw * raw.abs(), raw.clamp(-1, 1))
    amplitude = torch.zeros_like(orientation)
    for i, gain in enumerate(gains):
        if gain == 0:
            continue
        sign = -1 if gain > 0 else 1
        vote = orientation[2 * i] + sign * orientation[2 * i + 1]
        size = 0.05 * torch.minimum(n1[i], n2[i]) * gain.abs()
        amplitude[2 * i] = size * vote.sign()
        amplitude[2 * i + 1] = sign * amplitude[2 * i]
    return raw, amplitude, amplitude[:, None] * direction


@torch.no_grad()
def dense(cfg, w, ids, loc, heads):
    """Replay all 52 blocks separately for plain, written and reversed states.

    The toy caller sets core.YN to its two vocabulary IDs. Each run computes
    complete logits, including all positions and all eight unpruned sequences.
    """
    if len(cfg["layer_types"]) != 52 or cfg["layer_types"][43] != "mlp":
        raise ValueError("Expected the 52-block toy with an MLP at index 43")
    if ids.ndim != 2 or len(ids) != 8 or loc.shape != (8, 3):
        raise ValueError("Expected eight synthetic sequences")
    index = torch.arange(8), loc[:, 0]
    result = {}

    class Replay(Dory):
        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == 42:
                h = out[index]
                if self.sign == 0:
                    raw, amplitude, delta = _displacement(h, heads)
                    result.update(h42=h, raw=raw, amplitude=amplitude, delta=delta)
                else:
                    if not torch.equal(h, result["h42"]):
                        raise RuntimeError("Dense replay changed the prefix")
                    changed = result["amplitude"] != 0
                    selected = tuple(axis[changed] for axis in index)
                    out[selected] = h[changed] + self.sign * result["delta"][changed]
            elif j == 43:
                result[self.tag + "43"] = out[index]
            return out

    for tag, sign in (("plain", 0), ("write", 1), ("reverse", -1)):
        net = Replay(cfg, w, backend=recurrent)
        net.tag, net.sign = tag, sign
        logits = net.logits(ids, 1)[index]
        result[tag + "Final"] = logits[:, core.YN[0]] - logits[:, core.YN[1]]
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("Nonfinite dense trajectory")
    return result


@torch.no_grad()
def anchored(cfg, w, ids, loc, heads):
    """Freeze the packed prefill only. Replay all later positions unshared."""
    from rtm_repair_memodaydory_row_model import PackedLast

    if (
        len(cfg["layer_types"]) != 52
        or cfg["layer_types"][43] != "mlp"
        or cfg["n_input_layers"] + cfg["n_recurrent_layers"] > 42
    ):
        raise ValueError("Expected the loop seam before layer 42 and an MLP at 43")
    index = torch.arange(8), loc[:, 0]

    class Capture(PackedLast):
        frozen = None

        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == 42:
                if self.frozen is not None:
                    raise RuntimeError("Repeated reference prefill")
                self.frozen = out.clone()
            return out

    prefix = Capture(cfg, w)

    def stop(h):
        if prefix.frozen is None or not torch.equal(h, prefix.frozen[index]):
            raise RuntimeError("Unexpected edit in reference prefill")
        return torch.zeros(8, dtype=torch.bool)

    keep, _ = prefix.suffix(ids, loc, heads[0], "direct", stop)
    if len(keep) or prefix.frozen is None:
        raise RuntimeError("Expected to stop all rows after block 42")
    h = prefix.frozen[index]
    raw, amplitude, delta = _displacement(h, heads)
    result = {"h42": h, "raw": raw, "amplitude": amplitude, "delta": delta}
    active = amplitude != 0
    selected = tuple(axis[active] for axis in index)
    net = Dory(cfg, w, backend=recurrent)
    cond = net.conditions(1)[0]
    for tag, sign in (("plain", 0), ("write", 1), ("reverse", -1)):
        state = prefix.frozen.clone()
        if sign:
            state[selected] = h[active] + sign * delta[active]
        for j in range(43, 52):
            state = net.layer(state, j, cond)
            if j == 43:
                result[tag + "43"] = state[index]
        final = net.norm(state) * w["model.norm_f.weight"]
        logits = net.linear("lm_head", final)[index]
        result[tag + "Final"] = logits[:, core.YN[0]] - logits[:, core.YN[1]]
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("Nonfinite anchored trajectory")
    return result
