"""STAYSAIL. Learn paired marker/value attention from forced responses only."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

TOKENS = 19
WIDTH = 8
LAG = 5
PENALTY = 0.7
PROBES = 4 * WIDTH
STEPS = 96
LEARNING_RATE = 0.06
L2 = 0.001


class Selection(NamedTuple):
    value: torch.Tensor
    edit: torch.Tensor
    marker_pos: torch.Tensor
    value_pos: torch.Tensor
    edit_pos: torch.Tensor
    logits: torch.Tensor
    hard_logits: torch.Tensor


def _paths():
    """Lexicographic tie order by marker, then value. Exclude the workspace."""
    indices = torch.arange(TOKENS)
    distance = indices[None, :] - indices[:, None]
    valid = (distance >= 1) & (distance <= LAG)
    i, j = valid.nonzero(as_tuple=True)
    bias = -PENALTY * (distance[i, j] - 1).double()
    weights = torch.zeros((TOKENS, TOKENS), dtype=torch.float64)
    weights[i, j] = bias.exp()
    return i, j, bias, weights


def _soft(x, scores, weights):
    """[example,fold,probe,token] scores; return two values and one edit.

    The value-token marginal of a joint path softmax is proportional to
    exp(value[j]) * sum_i exp(marker[i]) * weights[i,j]. Softmaxing each
    probe first divides by constants that cancel in the final normalization.
    """
    attention = scores.softmax(-1)
    paths = (attention[:, :, :2] @ weights) * attention[:, :, 2:3]
    marginal = paths / paths.sum(-1, keepdim=True)
    read = torch.cat((marginal, attention[:, :, 3:4]), dim=2)
    result = torch.bmm(read.flatten(1, 2), x).reshape(*read.shape[:3], WIDTH)
    return result[:, :, :2], result[:, :, 2]


def _bilinear(value, edit, theta):
    """One shared affine-bilinear head per fold, independent of role order."""
    a = torch.cat((torch.ones_like(edit[..., :1]), edit), dim=-1)
    b = torch.cat((torch.ones_like(value[..., :1]), value), dim=-1)
    w = theta[:, PROBES:].reshape(-1, WIDTH + 1, WIDTH + 1)
    coef = torch.bmm(a.transpose(0, 1), w).transpose(0, 1)
    return (b * coef.unsqueeze(-2)).sum(-1)


def _initial(folds):
    # A fixed angular sequence, with no dependence on signal placement,
    # hidden coordinate conventions, targets or the number of held tools.
    size = PROBES + (WIDTH + 1) ** 2
    angle = math.pi * (3 - math.sqrt(5))
    initial = 0.05 * torch.cos(torch.arange(1, size + 1, dtype=torch.float64) * angle)
    return initial.repeat(folds, 1).requires_grad_()


def _train(x, forced, keep, weights):
    n = len(x)
    theta = _initial(len(keep))
    fold, row = keep.nonzero(as_tuple=True)
    target = forced[row]
    scale = 0.5 / keep.sum(1).double()[fold]
    # Each parameter row has its own mean signed binary cross-entropy and
    # coupled L2/2 penalty. Neither averaging nor gradients cross folds.
    optimizer = torch.optim.Adam(
        [theta], lr=LEARNING_RATE, weight_decay=L2, foreach=False
    )
    flat = x.flatten(0, 1)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        probes = theta[:, :PROBES].reshape(-1, WIDTH)
        scores = (
            (flat @ probes.T).T.reshape(len(keep), 4, n, TOKENS).permute(2, 0, 1, 3)
        )
        value, edit = _soft(x, scores, weights)
        logits = _bilinear(value, edit, theta)[row, fold]
        loss = (F.softplus(-target * logits).sum(1) * scale).sum()
        loss.backward()
        optimizer.step()
    return theta.detach()


def _read(x, theta, paths):
    """One already fitted parameter row per query. No target inputs."""
    i, j, bias, weights = paths
    scores = torch.bmm(theta[:, :PROBES].reshape(len(x), 4, WIDTH), x.transpose(1, 2))
    value, edit = _soft(x, scores[:, None], weights)
    # Hard decoding uses the maximum *joint* score, not independent maxima.
    joint = scores[:, :2, i] + scores[:, 2:3, j] + bias
    chosen = joint.argmax(-1)
    marker_pos, value_pos = i[chosen], j[chosen]
    edit_pos = scores[:, 3].argmax(-1)
    rows = torch.arange(len(x))
    hard_value = x[rows[:, None], value_pos]
    hard_edit = x[rows, edit_pos]
    # Here the first dimension is a singleton batch and each request
    # receives its own fitted parameters along the second dimension.
    logits = _bilinear(value.transpose(0, 1), edit.transpose(0, 1), theta)[0]
    hard_logits = _bilinear(hard_value[None], hard_edit[None], theta)[0]
    return Selection(
        value[:, 0], edit[:, 0], marker_pos, value_pos, edit_pos, logits, hard_logits
    )


@torch.inference_mode(False)
@torch.enable_grad()
def fit(x, forced, tools):
    """Predict the training prefix out of tool and the remainder with a full fit."""
    tools = torch.as_tensor(tools)
    n = len(forced)
    if (
        x.device.type != "cpu"
        or x.dtype != torch.float64
        or x.shape != (len(x), 20, WIDTH)
        or forced.device != x.device
        or forced.dtype != x.dtype
        or forced.shape != (n, 2)
        or tools.device != x.device
        or tools.dtype != torch.long
        or tools.shape != (n,)
        or not 0 < n <= len(x)
        or not torch.isfinite(x).all()
        or not (forced.abs() == 1).all()
    ):
        raise ValueError(
            "Expected 20x8 CPU double states, signed training pairs and int64 tools"
        )
    previous = torch.get_num_threads()
    try:
        if previous != 1:
            torch.set_num_threads(1)
        tokens = x[:, :TOKENS].detach().clone().contiguous()
        groups, inverse = tools.unique(sorted=True, return_inverse=True)
        if len(groups) < 2:
            raise ValueError("At least two training tools required")
        keep = groups[:, None] != tools[None, :]
        keep = torch.cat((keep, torch.ones((1, n), dtype=torch.bool)))
        paths = _paths()
        theta = _train(tokens[:n], forced.detach().clone(), keep, paths[-1])
        use = torch.cat((inverse, tools.new_full((len(x) - n,), len(groups))))
        result = _read(tokens, theta[use], paths)
        if any(not torch.isfinite(t).all() for t in result):
            raise ArithmeticError("Nonfinite STAYSAIL selection")
        return result
    finally:
        if previous != 1:
            torch.set_num_threads(previous)
