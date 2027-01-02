"""OUTRIGGER. Train source selection and a bilinear response on forced pairs."""

import torch
from torch.nn import functional as F

STEPS = 96
LEARNING_RATE = 0.06
L2 = 0.001


def _hidden(x):
    if x.shape != (len(x), 8, 8) or x.dtype != torch.float64 or x.device.type != "cpu":
        raise ValueError("Expected CPU double states with eight tokens of width eight")


def select(x, gate, roles):
    """Select independently at each requested role. A is 0, B is 1."""
    _hidden(x)
    if (
        gate.shape != (len(x),)
        or gate.dtype != x.dtype
        or gate.device != x.device
        or roles.shape != (len(x), 2)
        or roles.dtype != torch.long
        or roles.device != x.device
        or not ((roles == 0) | (roles == 1)).all()
    ):
        raise ValueError("Expected one scalar gate and two binary role indices per row")
    mean = (x[:, 2] + x[:, 4]) / 2
    difference = (x[:, 2] - x[:, 4]) / 2
    signed = (1 - 2 * roles) * gate[:, None]
    return mean[:, None, :] + signed[:, :, None] * difference[:, None, :]


def _features(x):
    """Factor [1,edit]' W [1,selected] into common and gated terms."""
    one = x.new_ones((len(x), 1))
    edit = torch.cat((one, x[:, 6]), dim=1)
    mean = torch.cat((one, (x[:, 2] + x[:, 4]) / 2), dim=1)
    diff = torch.cat((torch.zeros_like(one), (x[:, 2] - x[:, 4]) / 2), dim=1)
    base = (edit[:, :, None] * mean[:, None, :]).flatten(1)
    contrast = (edit[:, :, None] * diff[:, None, :]).flatten(1)
    return x[:, 1] - x[:, 3], base, contrast


def _train(features, forced, keep):
    # The last fold uses all training tools. A row of theta contains q and
    # the flattened 9x9 coefficient matrix, including both affine offsets.
    marker, base, contrast = features
    folds, rows = keep.nonzero(as_tuple=True)
    target = forced[rows]
    weight = 0.5 / keep.sum(1).to(forced)[folds]
    theta = forced.new_zeros((len(keep), 8 + 9 * 9), requires_grad=True)
    # Adam with coupled L2. Per fold this minimizes mean binary cross
    # entropy plus L2/2 times the squared norm of all fitted coefficients.
    optimizer = torch.optim.Adam(
        [theta], lr=LEARNING_RATE, weight_decay=L2, foreach=False
    )
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        q, w = theta[:, :8], theta[:, 8:]
        gate = (q @ marker.T).tanh()
        common = (w @ base.T)[folds, rows]
        delta = (gate * (w @ contrast.T))[folds, rows]
        # Only retained row/fold pairs enter this fold's loss. The gradient
        # of each parameter row comes exclusively from its own tool subset.
        logits = torch.stack((common + delta, common - delta), dim=1)
        losses = F.softplus(-logits * target).sum(dim=1)
        loss = (losses * weight).sum()
        loss.backward()
        optimizer.step()
    return theta.detach()


def _read(features, theta):
    marker, base, contrast = features
    gate = (marker * theta[:, :8]).sum(1).tanh()
    w = theta[:, 8:]
    common = (base * w).sum(1)
    delta = (contrast * w).sum(1)

    def response(g):
        return torch.stack((common + g * delta, common - g * delta), dim=1)

    hard = 2 * (gate > 0).to(gate) - 1
    return gate, response(gate), response(hard)


@torch.inference_mode(False)
@torch.enable_grad()
def fit(x, forced, tools):
    """Return gate and soft/hard logits, with columns in physical A, B order.

    Predictions on the training prefix exclude every row of the queried
    tool. Validation uses the single fit on the full training prefix.
    """
    _hidden(x)
    n = len(forced)
    tools = torch.as_tensor(tools)
    if (
        not 0 < n <= len(x)
        or not torch.isfinite(x).all()
        or tools.device != x.device
        or tools.dtype != torch.long
        or tools.shape != (n,)
        or forced.device != x.device
        or forced.dtype != x.dtype
        or forced.shape != (n, 2)
        or not (forced.abs() == 1).all()
    ):
        raise ValueError(
            "Expected finite inputs, signed double labels and int64 tool IDs"
        )
    previous = torch.get_num_threads()
    try:
        if previous != 1:
            torch.set_num_threads(1)
        # Make ordinary, untracked inputs even inside an inference-only caller.
        features = _features(x.detach().clone())
        groups, inverse = tools.unique(sorted=True, return_inverse=True)
        if len(groups) < 2:
            raise ValueError("Need multiple tools to exclude a whole group")
        keep = groups[:, None] != tools[None, :]
        keep = torch.cat((keep, torch.ones((1, n), dtype=torch.bool)), dim=0)
        theta = _train(tuple(z[:n] for z in features), forced.detach().clone(), keep)
        fold = torch.cat((inverse, tools.new_full((len(x) - n,), len(groups))))
        output = _read(features, theta[fold])
        if any(not torch.isfinite(t).all() for t in output):
            raise ArithmeticError("Nonfinite prediction")
        return output
    finally:
        if previous != 1:
            torch.set_num_threads(previous)
