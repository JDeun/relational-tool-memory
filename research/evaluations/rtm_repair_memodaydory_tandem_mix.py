"""TANDEM. Cross-fit forced contrasts, then write two residuals after layer zero.

Only training rows have paired labels. Each test-time computation accepts
a single input and mode. Batching does not pass predictions between modes.
"""

import numpy as np
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from rtm_repair_memodaydory_gudgeon_policy import memory, revise


def same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.numpy().tobytes() == b.numpy().tobytes()
    )


def bins(mask, n):
    """Soft bins depend only on a row's own non-padding length."""
    size = mask.sum(-1, keepdim=True)
    if mask.ndim != 2 or not torch.all(size > 0):
        raise ValueError("Empty body")
    center = (mask.long().cumsum(1) - 0.5) * n / size
    w = (1 - (center[:, None, :] - (torch.arange(n) + 0.5)[None, :, None]).abs()).relu()
    w = w * mask[:, None, :]
    return w / w.sum(-1, keepdim=True).clamp_min(1e-8)


def kernel(h, mask, n):
    """Linear and quadratic kernels without an outer product of features."""
    w = bins(mask, 8)
    z = torch.cat(
        [torch.bmm(w[i : i + 16], unit(h[i : i + 16])) for i in range(0, len(h), 16)]
    )
    z = unit(z.flatten(1).double())
    gram = z @ z[:n].T
    return (gram + gram.square()) / 2


def labels(parts, forced):
    if forced.shape != (len(parts), 2) or parts.shape[1] != 4:
        raise ValueError("Expected two signed interventions and four parts")
    if not torch.equal(parts[:, 2:].gather(1, parts[:, :2].long()), forced):
        raise ValueError("Conflicting training interventions")
    a, b = (forced.double() * 2 - 1).unbind(-1)
    flip = (a != b).double()
    return torch.cat(
        (
            torch.stack(((a + b) / 2, (a - b) / 2, flip * 2 - 1), 1),
            parts.double() * 2 - 1,
        ),
        1,
    )


def balanced(flip):
    n = len(flip)
    f = flip.sum().item()
    if not 0 < f < n:
        raise ValueError("Need both switching and holding examples")
    return torch.where(flip, n / (2 * f), n / (2 * (n - f))).double()


def paired(gram, y, tools, uniform=False):
    """KRR with identical regularization on the mean and the contrast.

    The upper block gets strictly out-of-tool predictions for downstream
    training. Neither centering nor a learned feature map precedes the split.
    """
    n = len(y)
    if gram.shape[1] != n or tools.shape != (n,) or len(tools.unique()) < 2:
        raise ValueError("Invalid fold layout")
    scores = y.new_empty((len(gram), y.size(1)))

    def solve(keep):
        g = gram[:n][keep][:, keep]
        target = y[keep]
        weight = (
            torch.ones_like(target[:, 0]) if uniform else balanced(target[:, 2] > 0)
        )
        return torch.linalg.solve(g + torch.diag(0.1 / weight), target)

    for t in tools.unique():
        hold = tools == t
        coef = solve(~hold)
        scores[:n][hold] = gram[:n][hold][:, ~hold] @ coef
    coef = solve(torch.ones(n, dtype=torch.bool))
    scores[n:] = gram[n:] @ coef
    if not torch.isfinite(scores).all():
        raise ArithmeticError("Invalid paired scores")
    return scores, coef


def terms(z):
    gate = (1 + z[:, 2].clamp(-1, 1)) / 2
    return torch.stack((z[:, 0] * (1 - gate), z[:, 1] * gate), 1)


def inject(x, z, axis, q):
    """Write common evidence once, changing only the last slot with source."""
    if x.size(1) != 4 or q.shape != (len(x),) or not (q.abs() <= 1).all():
        raise ValueError("Expected one request per four slots")
    pair = terms(z).to(x)
    change = torch.stack((pair[:, 0], pair[:, 1] * q), 1).to(x).clamp(-1, 1)
    out = x.clone()
    target = x[:, 2:]
    delta = target.norm(dim=-1) * change - target @ axis
    out[:, 2:] = target + delta[..., None] * axis
    return out


def run(net, x):
    from rtm_repair_memodaydory_gudgeon_read import suffix

    groups = []
    for i in range(0, len(x), 8):
        block = x[i : i + 8]
        w = x.new_tensor([[0.5, 0, 0.5, 0], [0, 0.5, 0, 0.5]]).expand(
            len(block), -1, -1
        )
        a, b = suffix(net, block, w)
        groups.append((a, b, torch.bmm(w, block)))
    return tuple(torch.cat(items) for items in zip(*groups, strict=True))


def experiment(net, x, z, axis, info, h, cache):
    n = len(z) - len(h["tools"])
    direction = torch.from_numpy(1 - 2 * info[:, :, 0])

    def apply(base, score, q):
        write = inject(base, score, axis, q)
        return (write, *run(net, write))

    by_mode = [apply(x, z, direction[:, m]) for m in range(2)]
    write, internal, fold, closed = [
        torch.stack(pair, 1) for pair in zip(*by_mode, strict=True)
    ]
    # Repeat the opposite direction on each request; never borrow a peer.
    opposite = torch.stack(
        [apply(x[n:], z[n:], -direction[n:, m])[1] for m in range(2)], 1
    )
    removed = apply(x[n:], z[n:], torch.zeros_like(direction[n:, 0]))[1]
    cache.update(
        writes=write.numpy(),
        internal=internal.numpy(),
        fold=fold.numpy(),
        output=closed.numpy(),
        opposite=opposite.numpy(),
        removed=removed.numpy(),
    )
    mask = torch.from_numpy(
        (np.asarray(h["tools"])[:, None] == 0) & (np.arange(2) == 0)
    )
    if mask.sum() != 32:
        raise ValueError("Unexpected revision size")
    before = internal[n:]

    def replay(changed):
        table = memory(revise(h) if changed else h)
        if not np.array_equal(table[:, :, 1:], info[n:, :, 1:]) or not np.array_equal(
            table[:, :, 0] != info[n:, :, 0], mask.numpy() & changed
        ):
            raise ValueError("Wrong revision scope")
        # Re-evaluate the affected requests through both real layers.
        rows = mask[:, 0]
        q = torch.from_numpy(1 - 2 * table[rows.numpy(), 0, 0])
        w, v, _, _ = apply(x[n:][rows], z[n:][rows], q)
        out = before.clone()
        out[mask] = v
        return w, out

    initial, new, undo, redo = [replay(flag) for flag in (False, True, False, True)]
    cache.update(
        edited=mask.numpy(),
        editNew=new[1].numpy(),
        editUndo=undo[1].numpy(),
        editAgain=redo[1].numpy(),
    )
    return {
        "otherStates": same(before[~mask], new[1][~mask]),
        "changedStates": not same(before[mask], new[1][mask]),
        "restoredStates": same(before, undo[1]),
        "reappliedStates": same(new[1], redo[1]),
        "liveWriteChanged": not same(initial[0], new[0]),
        "liveStateChanged": not same(initial[1], new[1]),
        "liveRestored": all(same(a, b) for a, b in zip(initial, undo, strict=True)),
        "liveReapplied": all(same(a, b) for a, b in zip(new, redo, strict=True)),
        "liveBaseline": same(initial[0], write[n:][mask]) and same(initial[1], before),
        "commonIntact": same(initial[0][:, :3], new[0][:, :3]),
        "foldAgreement": bool(
            (fold - internal).abs().max() <= 1e-4 * internal.abs().max().clamp_min(1)
        ),
        "actualWrite": not same(write[n:, 0], x[n:]),
    }


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_gudgeon_read import extract

    torch.use_deterministic_algorithms(True)
    net, cache = extract(checkpoint, prompts, train)
    features = torch.from_numpy(cache["features"])
    mask = torch.from_numpy(cache["mask"])
    info = np.concatenate([memory(h) for h in histories])
    if (
        features.shape[:2] != (4, 512)
        or info.shape != (512, 2, 15)
        or not np.all(info[:, :, 0].sum(1) == 1)
    ):
        raise ValueError("Unexpected prefix or roles")
    cache["info"] = info
    y = labels(torch.tensor(train["parts"]), torch.tensor(train["forced"]))
    tools = torch.tensor(histories[0]["tools"])
    scores = []
    for i, h in enumerate(features):
        gram = kernel(h, mask, len(y))
        score, coef = paired(gram, y, tools)
        cache["coef" + str(i)] = coef.numpy()
        scores.append(score)
        if i == 1:
            plain, alpha = paired(gram, y, tools, True)
            cache.update(unweighted=plain.numpy(), coefPlain=alpha.numpy())
    cache["scores"] = torch.stack(scores).numpy()
    x = torch.bmm(bins(mask, 4), features[1])
    # Fixed carrier from the frozen vocabulary, unrelated to training outcomes.
    emb = net.w["model.embed_tokens.weight"]
    axis = unit(emb[1] - emb[0])
    if axis.norm() < 0.99:
        raise ArithmeticError("Missing carrier")
    cache.update(slots=x.numpy(), axis=axis.numpy())
    proof = experiment(net, x, scores[1], axis, info, histories[1], cache)
    return cache, proof
