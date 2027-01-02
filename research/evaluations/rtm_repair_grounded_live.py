"""Compare plain prompts with live abstention and forced replay of stale signals."""

import numpy as np
import torch


def _logits(net, x):
    result = net(input_ids=x, use_cache=False, logits_to_keep=1)
    return result.logits[0, -1].float()


def _live(net, x, blocks, memory, signals, replay):
    calls = 0

    def hook(stage, scale):
        def apply(module, args):
            nonlocal calls
            if calls != stage:
                raise ValueError("Missing, repeated or out-of-order memory stage")
            calls += 1
            # Ordinary prompts have no tool route. Only the forced control
            # is allowed to use the previous request's two signals.
            if not replay:
                return None
            h = args[0]
            value, _, _ = memory.write(h[:, -1], signals[stage], scale)
            updated = h.clone()
            updated[:, -1] = value
            return (updated, *args[1:])

        return apply

    with (
        blocks[0].register_forward_pre_hook(hook(0, 0.04)),
        blocks[1].register_forward_pre_hook(hook(1, 0.02)),
    ):
        logits = _logits(net, x)
    if calls != 2:
        raise ValueError("Missing memory stage")
    return logits


@torch.no_grad()
def ordinary(net, tok, device, text, blocks, memory, mid, late):
    """Measure next-token drift using externally specified no-tool routing."""
    if len(text) != 24 or len(blocks) != 2 or blocks[0] is blocks[1]:
        raise ValueError("Expected 24 ordinary prompts and two distinct blocks")
    signals = []
    for values in (mid, late):
        if isinstance(values, np.ndarray):
            values = np.ascontiguousarray(values)
        signal = torch.as_tensor(values, dtype=torch.float64, device=device)
        if signal.shape != (24,) or not (signal.abs() <= 1 + 1e-12).all():
            raise ValueError("Expected 24 bounded stale signals at each stage")
        signals.append(signal)

    rows = []
    for i, prompt in enumerate(text):
        x = tok(str(prompt), return_tensors="pt").input_ids.to(device)
        pair = tuple(v[i : i + 1] for v in signals)
        base = _logits(net, x)
        live = _live(net, x, blocks, memory, pair, replay=False)
        stale = _live(net, x, blocks, memory, pair, replay=True)
        logp = base.double().log_softmax(-1)
        logq = stale.double().log_softmax(-1)
        kl = (logp.exp() * (logp - logq)).sum()
        rows.append(
            {
                "liveError": (base - live).abs().max(),
                "liveFirst": base.argmax(),
                "liveLast": live.argmax(),
                "staleTop": stale.argmax(),
                "staleError": (base - stale).abs().max(),
                "staleKL": kl.clamp_min(0),
                "liveTokens": x.new_tensor(x.shape[1]),
            }
        )

    result = {k: torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite ordinary prompt measurements")
    return result
