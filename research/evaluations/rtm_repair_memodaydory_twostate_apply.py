"""One-loop compact Dory reads with training-centered answer-state features."""

import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_pair as pair
import torch
import torch.nn.functional as F

ARMS = (
    "base",
    "directX",
    "directZ",
    "rtm",
    "strongX",
    "rowX",
    "rowZ",
    "rowRTM",
    "pairX",
    "pairZ",
    "pairRTM",
    "pairStrongX",
    "pairNoRelation",
)


def transform(feat, mu, mode):
    """Change only the answer block, retaining the relation and intercept."""
    if (
        mode not in ("row", "pair")
        or feat.ndim != 2
        or not len(feat)
        or feat.shape[1] < 3
        or feat.shape[1] % 2 != 1
        or mu.shape != (feat.shape[1] // 2,)
        or (mode == "pair" and len(feat) % 2)
    ):
        raise ValueError("Invalid centering mode, feature rows or training mean")
    u = feat[:, : len(mu)]
    if mode == "row":
        answer = F.normalize(u - mu, dim=1)
    else:
        a, b = u[::2], u[1::2]
        common = F.normalize((a + b) * 0.5 - mu, dim=1)
        offset = (a - b) * 0.5
        answer = torch.stack((common + offset, common - offset), dim=1).flatten(0, 1)
    return torch.cat((answer, feat[:, len(mu) :]), dim=1)


@torch.no_grad()
def apply(net, tok, marks, arm, weights):
    """Read a fresh adjacent A/B batch. The writer acts before the recurrent loop."""
    if arm not in ARMS:
        raise ValueError(f"Unknown two-state arm {arm}")
    if arm == "base":
        if weights is not None:
            raise ValueError("Base path takes no weights")
    elif weights is None or len(weights) != 3:
        raise ValueError("Expected coefficient, basis and training mean")
    ids = net.prepare(tok, marks)
    params = None if weights is None else weights[:2]
    if arm in ARMS[:5]:
        return pair.apply(net, ids, marks, arm, params)

    pos = core.positions(marks)
    mode = "row" if arm.startswith("row") else "pair"
    mu = weights[2]
    x = net.encode(ids)
    if arm in ("rowRTM", "pairRTM", "pairNoRelation"):
        # Remove only the explicit difference. Both reports still enter the model.
        feat = transform(
            core.features(x, pos, remove=arm == "pairNoRelation"), mu, mode
        )
        delta = core.writer(x, pos, feat, params)
        z = net.finish(x, 1, core.shifted(x, pos, delta))
        return core.margin(net, z, pos)

    z = net.finish(x, 1, x)
    state = z if arm in ("rowZ", "pairZ") else x
    feat = transform(core.features(state, pos), mu, mode)
    if arm == "pairStrongX":
        feat = pair.enhance(feat)
    return core.margin(net, z, pos) + (feat @ params[0]).squeeze(-1)
