# Xeniphs V2 — Global 1080p Dual-GPU Windows Upscaler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a native C++20/Win32/Direct3D 12 global real-time 720p→1080p @ 60 Hz Windows upscaling desktop app (`xeniphs.exe`) with Dual-GPU offload (NVIDIA GTX 1650 → Intel Iris Xe), custom SM 6.2 FP16/FP32 EASU+RCAS HLSL shaders, and a deterministic 60-second practical verification harness (Motion, 3D Shapes, Letters, Numbers).

**Architecture:** WGC D3D11 free-threaded capture into a 2-slot NT-shared texture/fence ring → D3D12 Compute SM 6.2 FP16/FP32 12-tap directional EASU → Pixel SM 6.2 FP16/FP32 5-tap anti-ringing RCAS + preallocated bitmap HUD → DirectComposition Flip-Discard 3-buffer waitable swap chain on `WDA_EXCLUDEFROMCAPTURE` click-through overlay.

**Tech Stack:** C++20, Win32, Direct3D 12, Direct3D 11 (WGC interop), DXGI 1.6, DirectComposition, Direct2D/DirectWrite, Windows.Graphics.Capture, Windows.Media.Ocr, HLSL SM 6.2 (DXC), CMake, Python 3.14 + NumPy/SciPy/PIL + FFmpeg.

## Global Constraints
- Target Hardware: Intel Core i7-11370H (Intel Iris Xe 96 EUs, 16 GB shared RAM) + NVIDIA GTX 1650 4 GB (no Tensor cores).
- Default adapter: Intel Iris Xe via `IDXGIFactory6::EnumAdapterByGpuPreference` / LUID; runtime switch to GTX 1650.
- Total GPU memory ≤ 256 MB; zero per-frame heap allocations in capture/upscale/present loop.
- Shaders compiled with HLSL SM 6.2 FP16 (`min16float`, `-enable-16bit-types`) + FP32 fallback embedded via CMake.
- Overlay window uses `WDA_EXCLUDEFROMCAPTURE`, click-through input/cursor mapping, clean `ClipCursor(nullptr)` teardown.
- Verification gates: SSIM ≥ 0.90 overall & per category, OCR ≥ 90% (≥ 12 px), locked 60 Hz (p99 ≤ 16.7 ms, 0 frames > 20 ms, GPU upscale ≤ 4.0 ms) on both Iris Xe and GTX 1650, blind Visual Critic reports nothing above minor.

## Tasks
1. Repo Init, Saved Superpowers Plan, CMake + DXC Shader Build System
2. GPU Adapter Selector (`IDXGIFactory6` / LUID) & Zero-Allocation Metrics Engine
3. Custom SM 6.2 HLSL Shaders (EASU + RCAS + HUD) & D3D12 Upscaler Core
4. Windows Graphics Capture (WGC) Zero-Copy Ring & Click-Through Overlay Window
5. 60 Hz MMCSS Upscale Session & Minimal Native Win32 Desktop App (`xeniphs.exe`)
6. Deterministic 60 Hz 4-Scenario Benchmark Suite (`xeniphs_bench.exe`) & Cross-Adapter Bridge
7. Accuracy, OCR (`xeniphs_ocr.exe`), Side-by-Side Critic Frames & 60 Hz Clip Evaluator
8. Full 60-Second Practical Verification Run & Blind Visual Critic Gate
9. Final Verification-Before-Completion & Delivery Summary
