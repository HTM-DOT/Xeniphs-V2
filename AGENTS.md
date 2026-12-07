# Project Rules — Windows Global 1080p Upscaler

- **Target Hardware**: Intel Core i7-11370H (Intel Iris Xe 96 EUs, 16 GB shared RAM) + NVIDIA GTX 1650 4 GB. No Tensor cores.
- **Dual-GPU First**: Default upscaling adapter is Intel Iris Xe (via `IDXGIFactory6` / LUID) with runtime switch to GTX 1650. Keep total GPU memory ≤ 256 MB and zero per-frame heap allocations.
- **Shader Discipline**: HLSL SM 6.2 with FP16 (`min16float`) + FP32 fallback; minimize memory-bandwidth passes for Iris Xe.
- **Verification Gates (Non-Negotiable)**:
  1. Never claim completion without running the 60 s practical test (Native 1080p vs. 720p→1080p) covering Motion, 3D Shapes, Letters, and Numbers.
  2. Must pass SSIM ≥ 0.90 overall and per category, OCR ≥ 90% (≥ 12 px), and locked 60 Hz (p99 ≤ 16.7 ms) on both Iris Xe and GTX 1650.
  3. Visual Critic subagent receives ONLY rendered frames/clips (zero code or reasoning) and must report no defects above "minor".