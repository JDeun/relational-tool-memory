"""Verify that the research environment can run PyTorch training kernels on CUDA."""

import json
import platform

import torch


def main():
    if not torch.version.cuda or not torch.cuda.is_available():
        raise SystemExit(f"CUDA unavailable (PyTorch {torch.__version__}, CUDA build {torch.version.cuda})")

    device = torch.device("cuda:0")
    for dtype in (torch.float32, torch.bfloat16):
        expected = torch.arange(64, device=device, dtype=dtype).repeat(64, 1)
        x = expected.clone().requires_grad_()
        y = x @ torch.eye(64, device=device, dtype=dtype)
        y.float().sum().backward()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        torch.testing.assert_close(x.grad, torch.ones_like(x), atol=0, rtol=0)

    print(json.dumps({
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": torch.cuda.get_device_capability(device),
        "verified": ["fp32_matmul_backward", "bf16_matmul_backward"],
    }, indent=2))


if __name__ == "__main__":
    main()
