"""BOWSPRIT. Paired-response heads on a common, label-free quadratic kernel.

Each row is one expression. Outputs are ordered (++,+-,-+,--). Training
rows are predicted only by models fitted on the other tools.
"""

import torch

RIDGE = 0.1
STEPS = 128


def components(p):
    """Return signed common, signed difference and flip mass, in that order."""
    pp, pn, np, nn = p.unbind(dim=1)
    return torch.stack((pp - nn, pn - np, pn + np), dim=1)


def _reconstruct(values):
    c, d, contrast = values.unbind(dim=1)
    f = (1 + contrast) / 2
    h = 1 - f
    # Deliberately do not clip individually incompatible predictions.
    return torch.stack((h + c, f + d, f - d, h - c), dim=1) / 2


def _simplex(p):
    """Euclidean projection onto the four-outcome probability simplex."""
    ordered = p.sort(dim=1, descending=True).values
    rank = torch.arange(1, 5, dtype=p.dtype)
    shifts = (ordered.cumsum(dim=1) - 1) / rank
    last = (ordered > shifts).sum(dim=1, keepdim=True) - 1
    return (p - shifts.gather(1, last)).clamp_min(0)


def _kernel(x):
    flat = x.flatten(1)
    scale = flat.norm(dim=1, keepdim=True)
    unit = flat / torch.where(scale > 0, scale, 1.0)
    gram = unit @ unit.T
    return (gram + gram.square()) / 2


def _targets(y):
    a, b = y.unbind(dim=1)
    flip = a != b
    n_flip = int(flip.sum())
    if n_flip == 0 or n_flip == len(y):
        raise ValueError("Need both hold and flip observations in every fit")
    # Group masses sum to n, split equally, recalculated inside each fold.
    counts = torch.where(flip, n_flip, len(y) - n_flip).to(y)
    inverse = 2 * counts / len(y)
    contrasts = torch.stack(((a + b) / 2, (a - b) / 2, 2 * flip.to(y) - 1), dim=1)
    code = 2 * (a < 0).long() + (b < 0).long()
    one_hot = torch.eye(4, dtype=y.dtype)[code, :3]
    return inverse, contrasts, one_hot


def _probabilities(logits):
    return torch.cat((logits, logits.new_zeros((len(logits), 1))), dim=1).softmax(dim=1)


def _joint(k, penalty, labels):
    """Full-batch preconditioned descent for weighted multinomial log loss.

    Penalize the three free RKHS weight vectors with 0.1/2 times squared
    norm, leaving the last logit identically zero. For features X and weights W,
    the Hessian is bounded by I_3 tensor (X' W X / 2 + 0.1 I), since the
    categorical covariance has operator norm at most 1/2. Taking a unit
    step in this fixed metric and writing the weights as X' alpha gives

      (K/2 + 0.1 W^-1) alpha_new = logits/2 + labels - probabilities.

    This system stays positive definite even with duplicate observations.
    """
    factor = torch.linalg.cholesky(k / 2 + penalty)
    alpha = torch.zeros_like(labels)
    for _ in range(STEPS):
        logits = k @ alpha
        rhs = logits / 2 + labels - _probabilities(logits)[:, :3]
        alpha = torch.cholesky_solve(rhs, factor)
    return alpha


def _predict(gram, y, train, test):
    k = gram[train][:, train]
    cross = gram[test][:, train]
    inverse, contrasts, classes = _targets(y[train])
    penalty = (RIDGE * inverse).diag()
    ridge = torch.linalg.solve(k + penalty, contrasts)
    joint = _joint(k, penalty, classes)
    raw = _reconstruct(cross @ ridge)
    return raw, _probabilities(cross @ joint)


@torch.no_grad()
def fit(x, y, tools):
    """Predict cross-fitted training rows followed by the full-fit validation rows."""
    n = len(y)
    tools = torch.as_tensor(tools)
    if (
        x.device.type != "cpu"
        or x.dtype != torch.float64
        or x.shape != (len(x), 8, 8)
        or y.device.type != "cpu"
        or y.dtype != torch.float64
        or y.shape != (n, 2)
        or tools.device.type != "cpu"
        or tools.dtype != torch.long
        or tools.shape != (n,)
        or not 0 < n <= len(x)
        or not torch.isfinite(x).all()
        or not (y.abs() == 1).all()
    ):
        raise ValueError(
            "Expected CPU float64 hidden states and signed training pairs with int64 tools"
        )
    groups = tools.unique(sorted=True)
    if len(groups) < 2:
        raise ValueError("Leave-one-tool-out needs at least two training tools")

    # There is no normalization or fitting across rows in this kernel.
    gram = _kernel(x)
    raw = x.new_empty((len(x), 4))
    joint = torch.empty_like(raw)
    indices = torch.arange(n)
    for g in groups:
        held = tools == g
        test = indices[held]
        raw[test], joint[test] = _predict(gram, y, indices[~held], test)
    if len(x) > n:
        test = torch.arange(n, len(x))
        raw[test], joint[test] = _predict(gram, y, indices, test)
    if not (torch.isfinite(raw).all() and torch.isfinite(joint).all()):
        raise ArithmeticError("Nonfinite head prediction")
    return {"raw": raw, "projected": _simplex(raw), "joint": joint}


def decode(p, roles, method):
    """Use a single row and requested role only. Callers threshold above zero."""
    if (
        p.shape != (len(p), 4)
        or p.device.type != "cpu"
        or p.dtype != torch.float64
        or roles.shape != (len(p), 2)
        or roles.device.type != "cpu"
        or roles.dtype != torch.long
        or not ((roles == 0) | (roles == 1)).all()
    ):
        raise ValueError("Expected four masses and two binary role indices per row")
    if method == "map":
        # argmax selects the first class in (++,+-,-+,--) on exact ties.
        code = p.argmax(dim=1, keepdim=True)
        negative = torch.where(roles == 0, code // 2, code % 2)
        return 1 - 2 * negative.to(p)
    c, d, f = components(p).unbind(dim=1)
    if method == "gated":
        c, d = (1 - f) * c, f * d
    elif method == "prior":
        # Undo equal stratum weighting for 3:1 natural hold-to-flip odds.
        # The common normalization factor is immaterial to the signs.
        c = 3 * c
    elif method != "marginal":
        raise ValueError("Unknown BOWSPRIT decision rule")
    return c[:, None] + (1 - 2 * roles) * d[:, None]
