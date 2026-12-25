"""Frozen benchmark & validation specification for NVIDIA L4 (sm_89) KDA redesign (READ-ONLY).

Protected by .agents/skills/kernel-opt/scripts/check_scope.py (Gate G3) and SHA256-pinned
in optimization/kda_l4/ledger.jsonl. Do NOT edit after V0 baseline lock.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SEED: int = 42
CHUNK: int = 16
HEAD_DIM: int = 128
L4_NUM_SMS: int = 58
L4_L2_MIB_NOMINAL: int = 48

# Exact per-(chunk, head) Roofline constants (CHUNK=16, D=128)
RECORD_BYTES: int = 13_824
K1_BYTES: int = 26_144
K1_DOT_FLOPS: int = 245_760
K2_BYTES_L2_HIT: int = 8_224
K2_BYTES_HBM_MISS: int = 22_048
K2_BF16_FLOPS: int = 1_703_936
E2E_BYTES_LOWER: int = 20_544  # 12,320 + 8,224 (WS 100% L2 hit)
E2E_BYTES_UPPER: int = 48_192  # 26,144 + 22,048 (WS 100% GDDR6 miss)

# G4 headline shape matrix: (BH, T) (5/6 overlap with 910B4 matrix; includes BH=58 L4 SM saturation)
G4_L4_HEADLINE_SHAPES: tuple[tuple[int, int], ...] = (
    (8, 8192),
    (8, 32768),
    (16, 32768),
    (32, 32768),
    (58, 32768),
    (32, 131072),
)

# E0 correctness & edge-case matrix: (B, H, T)
E0_EDGE_CASES: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (1, 1, 15),
    (1, 1, 17),
    (1, 4, 256),
    (2, 4, 256),
    (1, 4, 1000),
)

# E1 58-SM overlap crossover BH sweep
E1_BH_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16, 20, 29, 32, 48, 58, 64, 116)
E1_T_PARITY: int = 8192
E1_T_MAIN: int = 32768
E1_W: int = 32

# E2 48 MiB L2 residency window sweep (paired with SyncFull at every W)
E2_BH_LIST: tuple[int, ...] = (16, 32, 58)
E2_T: int = 32768
E2_W_SWEEP: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)

# E3 22.03 GiB usable GDDR6 long-context OOM scaling
E3_MAIN_BH: int = 32
E3_MAIN_T_SWEEP: tuple[int, ...] = (
    32768,
    65536,
    131072,
    262144,
    327680,  # 320K
    393216,  # 384K
    458752,  # 448K
    524288,  # 512K
)
E3_1M_BH: int = 16
E3_1M_T_SWEEP: tuple[int, ...] = (
    524288,   # 512K
    786432,   # 768K
    917504,   # 896K
    1048576,  # 1M
)

# Two-tier G1 precision gates
TIER_A_FP32_RTOL: float = 1e-5
TIER_A_FP32_ATOL: float = 1e-5
TIER_B_BF16_OUT_MAX: float = 5e-3
TIER_B_BF16_OUT_MEAN: float = 5e-4
TIER_B_BF16_S_MAX: float = 5e-3

# Timing & paired-validation protocol
NUM_TRIALS: int = 5
WARMUP: int = 20
ITERS: int = 50
NOISE_SPREAD_LIMIT_PCT: float = 5.0
SM_CLOCK_DRIFT_WARN_PCT: float = 8.0

# Promotion & stop gates
G4_GEOMEAN_MIN: float = 1.05
G4_MAX_REGRESSION_PCT: float = 5.0
STOP_BW_PCT: float = 70.0
STOP_HMMA_PCT: float = 60.0
STOP_K2_MFU_FALLBACK_PCT: float = 60.0
MAX_VARIANTS: int = 8

LEDGER_REQUIRED_FIELDS: tuple[str, ...] = (
    "timestamp",
    "git_sha",
    "bench_spec_sha256",
    "original_sha256",
    "candidate_sha256",
    "variant",
    "cuda_version",
    "driver_version",
    "torch_version",
    "triton_version",
    "fla_version",
    "ncu_available",
    "nvidia_smi_before",
    "nvidia_smi_after",
    "sm_clock_drift_pct",
    "throttle_reasons",
    "compiled_n_regs",
    "compiled_n_spills",
    "compiled_shared_bytes",
    "ptx_local_ops",
    "exact_cmd",
    "env_vars",
    "shape",
    "flush_l2",
    "median_ms",
    "mean_ms",
    "std_ms",
    "min_ms",
    "p10_ms",
    "p90_ms",
    "cv_pct",
    "spread_pct",
    "mem_alloc_inc_mib",
    "mem_reserved_mib",
    "mem_phys_used_mib",
    "g1_pass",
    "g2_pass",
    "g3_pass",
    "g4_pass",
    "verdict",
    "failure_reason",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
