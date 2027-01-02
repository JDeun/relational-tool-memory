"""R9366. Check nine source weights inside the frozen Qwen feed-forward block."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayconfidencepair_data as m
from rtm_repair_memodayfocusgpu_measure import exclusive


def capture(net, tok, bank, gemma):
    import rtm_repair_memodayfocuspair_train as qwen
    import torch
    from rtm_repair_memodayconfidencepair_layer import intervene, mix
    from rtm_repair_memodaypacked_layer import GENERAL

    core = m.transfer.gem if gemma else qwen
    block = net.model.language_model.layers[16]
    base = core.capture(net, tok, bank, False)
    source = torch.as_tensor(base["x"], device="cuda")
    combined = np.empty((2, 9, *source.shape[1:]), dtype=np.float32)
    errors = np.empty((9, 3), np.float64)
    tokens, end = qwen.inputs(tok, bank, "", 0)
    tokens, end = tokens.cuda(), end.cuda()
    index = torch.from_numpy(bank["index"][:4])
    lookup = qwen.indices(index).cuda()
    targets = qwen.anchors(index).cuda()
    before = core.through(net, tokens)[-1]
    for j in range(9):
        p = torch.full((256,), j / 8, dtype=torch.float32, device="cuda")
        h, d, alternative = mix(block, source.reshape(2, 256, -1), p, gemma)
        combined[0, j] = h.view_as(source[0]).cpu().numpy()
        combined[1, j] = d.view_as(source[0]).cpu().numpy()
        with intervene(block, end, lookup, targets, p[:16], gemma):
            actual = core.through(net, tokens)[-1]
        delta = (actual - before).abs()
        delta[targets, end[targets]] = 0
        errors[j] = [
            (actual[targets, end[targets]] - h[:16]).abs().max().item(),
            delta.max().item(),
            (h - alternative).abs().max().item(),
        ]
    # Exercise unrelated prompts with the new intervention unbound.
    unbound = []
    for question, _, _ in GENERAL:
        ids = torch.tensor(
            [tok(question, add_special_tokens=True).input_ids], device="cuda"
        )
        kwargs = {"input_ids": ids, "use_cache": False, "logits_to_keep": 1}
        a = net(**kwargs).logits[0, -1]
        with intervene(block, None, None, None, None, gemma):
            b = net(**kwargs).logits[0, -1]
        unbound.append(
            torch.stack([(a - b).abs().max(), a.argmax(), b.argmax()]).cpu().numpy()
        )
    return base | {
        "combined": combined,
        "intervention": errors,
        "unbound": np.stack(unbound),
    }


def main(path, dest, gemma=False):
    import torch
    import transformers

    n = 9367 if gemma else 9366
    out = dest / m.file(n, "gemma" if gemma else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected exclusive FP32 execution")
    if gemma:
        net, tok = m.transfer.gem._load(path)
        revision = m.transfer.gem.REVISION
    else:
        import qwen35_checkpoint as q

        net, tok = q.load_checkpoint(path)
        net.cuda()
        revision = q.REVISION
    original = [p._version for p in net.parameters()]
    exclusive()
    with torch.inference_mode():
        raw = capture(net, tok, m.read(9365), gemma)
    torch.cuda.synchronize()
    exclusive()
    if original != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Weight mutation or nonfinite output")
    m.io.save(
        out,
        {
            "run": n,
            "registration": m.REG,
            "sources": [m.PINS[9365]],
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "revision": revision,
            "tf32": False,
            "layout": "FP32. Mixed factors and mixed products at nine first-endpoint weights. Hook deviation at targets, deviation elsewhere and covariance identity error. Unbound logits on 24 prompts.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
