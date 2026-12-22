"""R7581. An odd correction to the unmarked edit, before the frozen final MLP."""

import rtm_repair_memoselect_layer as prior
import torch

MODES = prior.MODES
LIMIT = 0.01


def centered(x):
    if x.ndim != 3 or x.shape[0] != 3:
        raise ValueError("Expected unmarked and both preferences")
    base, first, last = x
    odd = (first - last) * 0.5
    return torch.stack([base, base + odd, base - odd])


def magnitude(x):
    return x.square().mean(-1).sqrt()


def limit(x):
    # A common scalar is necessary to keep the same midpoint.
    peak = magnitude(x).amax(0)
    scale = LIMIT / peak.clamp_min(LIMIT)
    return x * scale[None, :, None], scale


def discrepancy(x):
    return ((x[1] + x[2]) * 0.5 - x[0]).abs().amax(-1)


def proposals(tail, rec, net, gate, distance, mode, only=None):
    edits, z = prior.candidates(tail, rec, net, distance, mode)
    if only is None:
        w = torch.stack([gate(z, s) for s in prior.SIGNS])
        old = torch.stack([prior.blend(edits, u) for u in w])
    elif only in (1, 2):
        old = edits[:, only].unsqueeze(0).expand(3, -1, -1)
    else:
        raise ValueError("Bad single-source path")
    return old, centered(old)


def paths(tail, rec, readers, gates, dist, only=None):
    values, errors = [], []
    for mode, reader, gate in zip(MODES, readers, gates, strict=True):
        old, new = proposals(tail, rec, reader, gate, dist, mode, only)

        def render(x, m=mode):
            return torch.stack([prior.render(tail, rec, t, m) for t in x])

        values.append(render(new))
        errors.append(discrepancy(new))
        if mode == "feedback":
            original = render(old)
            restricted, scale = limit(new)
            cap = render(restricted)
            actual = new
            previous = discrepancy(old)
            post = discrepancy(values[0])
    hidden = values[0][:1].expand(3, -1, -1)
    values.extend([hidden, original, centered(original)])
    return {
        "logits": torch.stack(values, 1),
        "clip": cap,
        "scale": scale,
        "midError": torch.stack(errors),
        "priorError": previous,
        "postError": post,
        "step": actual,
        "norm": magnitude(actual),
    }


def final_states(tail, rec, edits):
    h = rec["h"]
    return torch.stack(
        [tail.replay(h + prior.rms(h) * x, rec["skip"], rec["aux"]) for x in edits]
    )
