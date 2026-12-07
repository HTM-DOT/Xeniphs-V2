# Xeniphs V2 Upgrade Plan — Cursor Fix, SMAA 1x, and Game Detail (CNN FP16)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Fix the double-cursor bug in custom-cursor games (e.g., Roblox), add a pre-upscale HLSL SM 6.2 FP16/FP32 SMAA 1x pass at 720p (≤ 0.9 ms on Iris Xe), add an offline-trained `Game Detail (CNN FP16)` tiled `groupshared` residual super-resolution preset + anti-ringing RCAS guard, expand the 60 s benchmark to 6 scenarios, and pass all accuracy, high-frequency edge, OCR, 60 Hz dual-GPU performance, and blind Visual Critic gates.

## Tasks
1. Save Upgrade Plan, Add Config Enums (`UpscalePreset`, `AntiAliasingMode`), and Fix Double-Cursor Bug (`wgc_capture`, `overlay_window`, `upscale_session`, `test_unit`).
2. Pre-Upscale SMAA 1x Pass at 720p (`smaa_luts.h`, `smaa_edge/weights/blend.hlsl`, `d3d12_upscaler`, ≤ 0.9 ms Iris Xe).
3. Offline NumPy CNN Training (`src/tools/train_cnn.py`) → Embedded `src/upscaler/cnn_weights.h`.
4. Tiled `groupshared` `Game Detail (CNN FP16)` Shaders (`cnn_layer1..3`, `cnn_reconstruct`) + Anti-Ringing `rcas.hlsl`.
5. Update Native Win32 UI (`main.cpp`) & HUD Telemetry (`upscale_session.cpp`).
6. Expand 60-Second Benchmark to 6 Scenarios (`Distant_Detail`, `Aliasing_Stress`) & Upgrade `eval_metrics.py` (SSIM, MS-SSIM, PSNR, Gradient PSNR, Laplacian PSNR, 3-way Critic frames + 60 Hz MP4).
7. Full 60-Second Benchmark Run & Blind Visual Critic Gate.
8. Final Verification-Before-Completion & Delivery Report.
