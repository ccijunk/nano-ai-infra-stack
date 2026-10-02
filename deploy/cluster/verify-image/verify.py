"""T0b cluster verification: print torch CUDA state and GPU name.

GPU pod expects: cuda_available=True + device name 3050 Ti.
CPU pod runs same script with CUDA_VISIBLE_DEVICES="" -> cuda_available=False.
"""

import json

import torch

info = {
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "device_count": torch.cuda.device_count(),
    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}

# sanity op on the device we expect to use (GPU pod: cuda; CPU pod: cpu)
dev = "cuda" if info["cuda_available"] else "cpu"
x = torch.randn(64, 64, device=dev)
info["matmul_ok"] = bool((x @ x).shape == (64, 64))
info["device_used"] = dev

print("VERIFY_JSON " + json.dumps(info))
