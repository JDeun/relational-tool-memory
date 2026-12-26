"""R767. Fit valid joint probabilities, with no observed tool labels in the objective."""

import rtm_joint_cells as joint
import torch


def fit(train, distribution, test):
    center = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-8)
    features = (train - center) / scale
    w = train.new_zeros(train.shape[1], 4, requires_grad=True)
    bias = train.new_zeros(4, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, bias],
        max_iter=200,
        max_eval=400,
        tolerance_grad=1e-9,
        tolerance_change=1e-13,
        line_search_fn="strong_wolfe",
    )

    def evaluate():
        opt.zero_grad()
        prediction = (features @ w + bias).log_softmax(1)
        loss = -(distribution * prediction).sum(1).mean() + 0.005 * w.square().sum()
        loss.backward()
        return loss

    opt.step(evaluate)
    value = float(evaluate().detach())
    gradient = max(float(t.grad.abs().max()) for t in (w, bias))
    assert gradient <= 1e-5, gradient
    with torch.no_grad():
        prob = (((test - center) / scale) @ w + bias).softmax(1)
        assert (prob > 0).all() and (prob.sum(1) - 1).abs().max() < 1e-12
    return prob, {"iterations": opt.state[w]["n_iter"], "maxGradient": gradient, "objective": value}


def study():
    training = []

    def recover(x, ctx, targets):
        n = len(targets)
        values = x.new_full((len(x) - n, 4), torch.nan)
        for k in range(4):
            a, c = ctx[:n] == k, ctx[n:] == k
            values[c], stats = fit(x[:n][a], targets[a], x[n:][c])
            training.append(stats)
        assert torch.isfinite(values).all()
        return values

    report = joint.study(recover)
    assert len(training) == 28
    return report | {
        "run": 767,
        "order": ["conditional", "softmaxCells"],
        "maxGradient": max(v["maxGradient"] for v in training),
        "maxIterations": max(v["iterations"] for v in training),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    joint.b.decoder.print_report(study())
