# Hardware report: Apple M1 Max, macOS 27.2.1

Matrix row (docs/community-benchmarks.md):

| Mac | MLX | ANE | Auto uses ANE | Heterogeneous |
|---|---|---|---|---|
| Apple M1 Max (64 GB, macOS 27.2.1) | ✓ | untested | no | untested |

## Environment

| | |
|---|---|
| SoC | Apple M1 Max (MacBookPro18,2) |
| Memory | 64 GB |
| macOS | 27.2.1 (26B131) |
| Python | 3.12.1 |
| mlx | 0.32.2 |
| coremltools | None |
| numpy | 2.1.3 |
| laya-apple | 1.7.0 @ 5a585c90497b |
| Shipped routing profile matches | no |

Configuration: quick, warmup 3, iters 20, latency measured in-process (one process for every configuration). Wall time 18 s.

## laya-typed-decisions

Revision `f9ab0b228f0fc0f14d873dbc99038f135c2da1b2`, weights sha256 `4fa56de72383a9d3efa9cfa78955733c81b9fc8067a587ca4beb82c78107a24e`.

- MLX FP16 parity: passed
- ANE parity: unavailable: BackendUnavailableError: device='ane' needs coremltools: install the [ane] extra (uv sync --extra ane)
  - to build and validate here: `uv run laya-apple artifacts build laya-typed-decisions`
- auto routing (profile: None):
  - L64 q1: gpu (ane_runtime_unavailable)
  - L96 q1: gpu (ane_runtime_unavailable)
  - L128 q1: gpu (ane_runtime_unavailable)
  - L256 q1: gpu (ane_runtime_unavailable)
  - L512 q1: gpu (ane_runtime_unavailable)
  - L1024 q1: gpu (ane_runtime_unavailable)
  - L64 q4: gpu (ane_runtime_unavailable)
  - L128 q4: gpu (ane_runtime_unavailable)
- heterogeneous: skipped: no validated ANE artifacts on this machine

Warm latency, in-process:

| L | q | device | forward P50/P95/P99 ms | predict P50/P95/P99 ms |
|---:|---:|---|---|---|
| 64 | 1 | gpu | 13.00 / 13.08 / 13.10 | 13.21 / 13.48 / 13.63 |
| 128 | 1 | gpu | 17.69 / 17.86 / 17.88 | 17.69 / 17.82 / 17.88 |
| 512 | 1 | gpu | 57.35 / 60.76 / 72.45 | 56.83 / 60.56 / 60.61 |
| 128 | 4 | gpu | 54.16 / 57.56 / 59.18 | 54.73 / 59.34 / 59.65 |
