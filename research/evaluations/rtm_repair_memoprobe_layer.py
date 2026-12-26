"""Weight a confirmed record by disagreement of single-record decoder responses."""

import rtm_repair_memoselect_layer as prior
import torch
from rtm_repair_memolearn_layer import rms


def weight(x, y):
    nx = x.norm(dim=-1)
    ny = y.norm(dim=-1)
    both = (nx > 1.0e-12) & (ny > 1.0e-12)
    cosine = (x * y).sum(-1) / torch.where(both, nx * ny, 1.0)
    return torch.where(both, (1 - cosine.clamp(-1, 1)) * 0.5, 0.0)


def paths(tail, rec, readers, gates, dist):
    logits, weights = [], []
    h = rec["h"]

    def response(v):
        return tail.replay(h + rms(h) * v, rec["skip"], rec["aux"])

    step = None
    for mode, reader, gate in zip(prior.MODES, readers, gates, strict=True):
        edits, z = prior.candidates(tail, rec, reader, dist, mode)
        base = prior.blend(edits, gate(z, 0))
        x, y = edits[:, 1], edits[:, 2]

        def render(edit, mode=mode):
            return prior.render(tail, rec, edit, mode)

        fixed = render(base)
        before = weight(x, y)
        if mode == "feedback":
            rx, ry = response(x), response(y)
            after = weight(rx - rec["replayed"], ry - rec["replayed"])
            solo = [tail.project(rx), tail.project(ry)]
            angles = (after, before)
        else:
            solo = [render(x), render(y)]
            angles = (before,)
        for alpha in angles:
            weights.append(alpha)
            a = alpha[:, None]
            mixed = [(1 - a) * base + a * v for v in (x, y)]
            logits.append(torch.stack([fixed, *map(render, mixed), *solo]))
            if step is None:
                step = torch.stack([base, *mixed, x, y])
    return torch.stack(logits), torch.stack(weights), step
