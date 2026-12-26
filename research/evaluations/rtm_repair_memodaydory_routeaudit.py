"""Full-sequence, one-loop reference for rerouting a report attention read."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_routecheck import reference


@torch.no_grad()
def run(cfg, weights, tokens, marks, spans, layer, policy, direct=False):
    """Return Yes-minus-No scores, original source masses and capped increments."""
    kinds = cfg["layer_types"]
    if (
        type(layer) is not int
        or not 0 <= layer < len(kinds)
        or kinds[layer] != "full_attention"
        or type(direct) is not bool
    ):
        raise ValueError("Select one full attention layer and a placement")
    if (
        tokens.ndim != 2
        or min(tokens.shape) < 1
        or tokens.dtype != torch.long
        or marks.shape != (len(tokens), 3)
        or marks.dtype != torch.long
        or marks.device != tokens.device
    ):
        raise ValueError("Expected full token rows and position triples")
    rows = torch.arange(len(tokens), device=tokens.device)
    last = marks[:, 0]
    path = f"model.layers.{layer}."

    class Replay(Dory):
        mass = delta = None
        inserted = False

        def mix(self, x, name, kind):
            # Keep the ordinary attention path (including all biases) intact.
            output = super().mix(x, name, kind)
            if name == path + "mixer.":
                if self.mass is not None:
                    raise ArithmeticError("Repeated attention intervention")
                b, t, _ = x.shape
                q, k, v = (
                    self.linear(name + tag + "_proj", x)
                    .reshape(b, t, -1, cfg["head_dim"])
                    .transpose(1, 2)
                    for tag in "qkv"
                )
                original, changed, self.mass = reference(q, k, v, spans, last, policy)
                self.projected = (changed - original).flatten(1) @ weights[
                    name + "o_proj.weight"
                ].T
            return output

        def insert(self, state):
            if self.inserted or self.delta is None:
                raise ArithmeticError("Expected one correction after the chosen read")
            self.inserted = True
            out = state.clone()
            out[rows, last] += self.delta
            return out

        def layer(self, x, j, cond=None):
            state = super().layer(x, j, cond)
            if j == layer:
                update = self.projected
                if cond is not None:
                    update = update * (
                        1 + self.linear(path + "loop_conditioning.gate_head", cond)
                    )
                # Use the original residual output, also for the delayed control.
                cap = state[rows, last].norm(dim=1) * 0.05
                size = update.norm(dim=1)
                scales = torch.ones_like(size)
                clipped = size > cap
                scales[clipped] = cap[clipped] / size[clipped]
                self.delta = update * scales[:, None]
                if not direct:
                    return self.insert(state)
            if direct and j == len(kinds) - 1 and j >= self.end:
                return self.insert(state)
            return state

    model = Replay(cfg, weights, backend=recurrent)
    # With no output block, the final pre-norm state follows the loop seam.
    after = model.insert if direct and model.end == len(kinds) else None
    final = model.finish(model.encode(tokens), 1, after=after)
    if not model.inserted:
        raise ArithmeticError("Missing intervention")
    scores = core.margin(model, final, core.positions(marks))
    if not torch.isfinite(scores).all() or not torch.isfinite(model.delta).all():
        raise ArithmeticError("Nonfinite attention intervention")
    return scores, model.mass, model.delta
