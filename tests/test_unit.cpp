#include "common/types.h"
#include "common/gpu_selector.h"
#include "common/metrics.h"
#include "common/preset_io.h"
#include "upscaler/d3d12_upscaler.h"
#include "upscaler/wgc_capture.h"
#include "upscaler/overlay_window.h"
#include <dwmapi.h>
#include <windows.graphics.capture.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace xeniphs;
using Microsoft::WRL::ComPtr;

namespace {

int gPass = 0;
int gFail = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++gFail; \
        } else { \
            ++gPass; \
        } \
    } while (0)

bool FilterMatches(const std::string& filter, const char* tag) {
    return filter.empty() || filter.find(tag) != std::string::npos;
}

void TestMathAndRects() {
    RectI r1 = ComputeAspectDestRect(1280, 720, 1920, 1080, true);
    CHECK(r1.x == 0 && r1.y == 0 && r1.width == 1920 && r1.height == 1080);

    RectI r2 = ComputeAspectDestRect(960, 720, 1920, 1080, true);
    CHECK(r2.x == 240 && r2.y == 0 && r2.width == 1440 && r2.height == 1080);

    RectI r3 = ComputeAspectDestRect(960, 720, 1920, 1080, false);
    CHECK(r3.x == 0 && r3.y == 0 && r3.width == 1920 && r3.height == 1080);

    RECT dwm{100, 100, 100 + 1296, 100 + 760};
    RECT client{108, 132, 108 + 1280, 132 + 720};
    D3D11_BOX box{};
    uint32_t cw = 0, ch = 0;
    CHECK(ComputeClientCropBox(dwm, client, 1296, 760, box, cw, ch));
    CHECK(box.left == 8 && box.top == 32 && cw == 1280 && ch == 720);

    RECT zeroClient{0, 0, 0, 0};
    CHECK(!ComputeClientCropBox(dwm, zeroClient, 1296, 760, box, cw, ch));
}

void TestGpuSelector() {
    auto adapters = EnumerateHardwareAdapters();
    std::printf("Detected %zu hardware adapters:\n", adapters.size());
    for (const auto& a : adapters) {
        std::printf("  - %s (vendor=0x%04X, VRAM=%.0f MB, iGPU=%d, dGPU=%d)\n",
            WideToUtf8(a.description).c_str(),
            a.vendorId,
            static_cast<double>(a.dedicatedVideoMemory) / (1024.0 * 1024.0),
            a.isIntegrated ? 1 : 0,
            a.isDiscrete ? 1 : 0);
    }
    CHECK(adapters.size() >= 2);

    ComPtr<IDXGIAdapter1> igpu, dgpu;
    AdapterInfo iInfo{}, dInfo{};
    CHECK(SUCCEEDED(SelectAdapter(GpuPreferenceMode::Auto, nullptr, igpu, iInfo)));
    CHECK(iInfo.isIntegrated);
    CHECK(igpu != nullptr);

    CHECK(SUCCEEDED(SelectAdapter(GpuPreferenceMode::DiscreteGpu, nullptr, dgpu, dInfo)));
    CHECK(dInfo.isDiscrete);
    CHECK(dgpu != nullptr);
    CHECK(iInfo.luid.LowPart != dInfo.luid.LowPart || iInfo.luid.HighPart != dInfo.luid.HighPart);

    ComPtr<ID3D12Device> devI, devD;
    CHECK(SUCCEEDED(D3D12CreateDevice(igpu.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&devI))));
    CHECK(SUCCEEDED(D3D12CreateDevice(dgpu.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&devD))));
    CHECK(CheckNativeFp16Support(devI.Get()));
    CHECK(CheckNativeFp16Support(devD.Get()));
}

void TestMetricsRecorder() {
    FrameMetricsRecorder rec;
    rec.Reserve(101);
    for (uint32_t i = 0; i < 101; ++i) {
        FrameTimingSample s{};
        s.frameIndex = i;
        s.frameTimeMs = (i >= 99) ? 21.0 : 16.0;
        s.gpuUpscaleMs = 1.5;
        s.crossGpuCopyMs = 0.5;
        s.localMemMB = 40.0;
        s.sharedMemMB = 20.0;
        s.cpuPercent = 4.0;
        rec.Record(s);
    }
    PerfSummary sum = rec.ComputeSummary();
    CHECK(sum.frameCount == 101);
    CHECK(sum.framesOver20Ms == 2);
    CHECK(std::abs(sum.maxFrameTimeMs - 21.0) < 1e-6);
    CHECK(std::abs(sum.p99FrameTimeMs - 21.0) < 1e-6);
    CHECK(std::abs(sum.peakTotalGpuMemMB - 60.0) < 1e-6);
    CHECK(std::abs(sum.avgGpuUpscaleMs - 1.5) < 1e-6);
}

void RunUpscalerSuiteOnAdapter(GpuPreferenceMode mode, const char* label) {
    ComPtr<IDXGIAdapter1> adapter;
    AdapterInfo info{};
    CHECK(SUCCEEDED(SelectAdapter(mode, nullptr, adapter, info)));

    D3D12Upscaler up;
    CHECK(up.Init(adapter.Get(), info, 1920, 1080, nullptr, true));
    CHECK(up.SupportsNativeFp16());

    const uint32_t srcW = 1280, srcH = 720;
    std::vector<uint8_t> src(static_cast<size_t>(srcW) * srcH * 4, 0);

    // 1. Flat gray (128, 128, 128) check in FP16: must stay within +-1 of 128 everywhere
    for (size_t i = 0; i < src.size(); i += 4) {
        src[i + 0] = 128; src[i + 1] = 128; src[i + 2] = 128; src[i + 3] = 255;
    }
    ID3D12Resource* tex = up.EnsureTestInputTexture(srcW, srcH, src.data());
    CHECK(tex != nullptr);

    UpscalerConfig cfg{};
    cfg.preset = UpscalePreset::FastEasu;
    cfg.aaMode = AntiAliasingMode::Off;
    cfg.sharpness = 0.5f;
    cfg.forceFp32 = false;
    GpuTimingResult timing{};
    CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));

    std::vector<uint8_t> outFp16;
    CHECK(up.ReadbackLastFrameBGRA(outFp16));
    int maxGrayErr = 0;
    for (size_t i = 0; i < outFp16.size(); i += 4) {
        maxGrayErr = std::max(maxGrayErr, std::abs(static_cast<int>(outFp16[i]) - 128));
        maxGrayErr = std::max(maxGrayErr, std::abs(static_cast<int>(outFp16[i + 1]) - 128));
        maxGrayErr = std::max(maxGrayErr, std::abs(static_cast<int>(outFp16[i + 2]) - 128));
    }
    CHECK(maxGrayErr <= 1);

    // 2. Centered white box + diagonal/text-like high-contrast pattern -> check centering, FP16 vs FP32 equivalence, & anti-ringing
    for (uint32_t y = 0; y < srcH; ++y) {
        for (uint32_t x = 0; x < srcW; ++x) {
            uint8_t v = 20;
            // Centered box [320, 960) x [180, 540)
            if (x >= 320 && x < 960 && y >= 180 && y < 540) v = 235;
            // Fine 1-px impulse / checkerboard strip at top
            if (y == 40 && (x % 2 == 0)) v = 240;
            size_t idx = (static_cast<size_t>(y) * srcW + x) * 4;
            src[idx + 0] = v;
            src[idx + 1] = static_cast<uint8_t>((v == 235) ? 200 : v);
            src[idx + 2] = static_cast<uint8_t>((v == 235) ? 180 : v);
            src[idx + 3] = 255;
        }
    }
    tex = up.EnsureTestInputTexture(srcW, srcH, src.data());
    CHECK(tex != nullptr);

    cfg.sharpness = 0.35f;
    cfg.forceFp32 = false;
    CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));
    CHECK(up.ReadbackLastFrameBGRA(outFp16));

    cfg.forceFp32 = true;
    std::vector<uint8_t> outFp32;
    CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));
    CHECK(up.ReadbackLastFrameBGRA(outFp32));

    // Check anti-ringing bounds [20, 240] and FP16 vs FP32 delta
    int maxDelta = 0;
    double sumDelta = 0.0;
    int minVal = 255, maxVal = 0;
    double sumX = 0.0, sumY = 0.0, countWhite = 0.0;
    for (uint32_t y = 0; y < 1080; ++y) {
        for (uint32_t x = 0; x < 1920; ++x) {
            size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
            for (int c = 0; c < 3; ++c) {
                int d = std::abs(static_cast<int>(outFp16[idx + c]) - static_cast<int>(outFp32[idx + c]));
                if (d > maxDelta) maxDelta = d;
                sumDelta += d;
                int v16 = outFp16[idx + c];
                if (v16 < minVal) minVal = v16;
                if (v16 > maxVal) maxVal = v16;
            }
            if (y >= 200 && y < 880 && outFp16[idx] > 128) {
                sumX += static_cast<double>(x);
                sumY += static_cast<double>(y);
                countWhite += 1.0;
            }
        }
    }
    const double meanDelta = sumDelta / (1920.0 * 1080.0 * 3.0);
    const double cx = sumX / std::max(1.0, countWhite);
    const double cy = sumY / std::max(1.0, countWhite);
    std::printf("  [%s] FP16 vs FP32 maxDelta=%d, meanDelta=%.4f, bounds=[%d,%d], center=(%.2f, %.2f)\n",
        label, maxDelta, meanDelta, minVal, maxVal, cx, cy);
    CHECK(maxDelta <= 2);
    CHECK(meanDelta < 0.5);
    CHECK(minVal >= 20 && maxVal <= 240);
    // Centered box in 1920x1080 has geometric center (959.5, 539.5)
    CHECK(std::abs(cx - 959.5) < 0.5);
    CHECK(std::abs(cy - 539.5) < 0.5);

    // 3. Warmed-up 120-frame GPU upscale timing (FP16) & memory footprint
    cfg.forceFp32 = false;
    double sumGpuMs = 0.0;
    double peakMemMB = 0.0;
    uint32_t counted = 0;
    for (int f = 0; f < 140; ++f) {
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, false, "HUD TEST | 60.0 FPS", timing));
        if (f >= 20) {
            sumGpuMs += timing.gpuUpscaleMs;
            peakMemMB = std::max(peakMemMB, timing.localMemMB + timing.sharedMemMB);
            ++counted;
        }
    }
    up.WaitIdle();
    const double avgGpuMs = sumGpuMs / std::max<uint32_t>(1, counted);
    std::printf("  [%s] 120-frame avg GPU upscale=%.3f ms, peak GPU mem=%.2f MB\n", label, avgGpuMs, peakMemMB);
    CHECK(avgGpuMs > 0.0 && avgGpuMs <= 4.0);
    CHECK(peakMemMB <= 256.0);
}

void TestUpscalerBothGpus() {
    RunUpscalerSuiteOnAdapter(GpuPreferenceMode::Auto, "Iris Xe (iGPU)");
    RunUpscalerSuiteOnAdapter(GpuPreferenceMode::DiscreteGpu, "GTX 1650 (dGPU)");
}

LRESULT CALLBACK DummyTestWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd, &ps);
        RECT rc{};
        GetClientRect(hwnd, &rc);
        HBRUSH br = CreateSolidBrush(RGB(40, 200, 120));
        FillRect(hdc, &rc, br);
        DeleteObject(br);
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

void TestWgcAndOverlay(bool requireWgc) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &DummyTestWndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"XeniphsDummyTargetClass";
    RegisterClassExW(&wc);

    RECT adj{0, 0, 1280, 720};
    AdjustWindowRectEx(&adj, WS_OVERLAPPEDWINDOW, FALSE, 0);
    HWND target = CreateWindowExW(
        0, L"XeniphsDummyTargetClass", L"XeniphsDummy720p",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        50, 50, adj.right - adj.left, adj.bottom - adj.top,
        nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
    CHECK(target != nullptr);
    ShowWindow(target, SW_SHOW);
    UpdateWindow(target);

    ComPtr<IDXGIAdapter1> adapter;
    AdapterInfo info{};
    CHECK(SUCCEEDED(SelectAdapter(GpuPreferenceMode::Auto, nullptr, adapter, info)));

    OverlayWindow overlay;
    CHECK(overlay.Create(target));
    DWORD aff = 0;
    CHECK(GetWindowDisplayAffinity(overlay.Hwnd(), &aff) && aff == WDA_EXCLUDEFROMCAPTURE);
    CHECK(overlay.Width() == 1920 && overlay.Height() == 1080);

    D3D12Upscaler up;
    CHECK(up.Init(adapter.Get(), info, overlay.Width(), overlay.Height(), overlay.Hwnd(), true));

    // Always test the D3D11->D3D12 NT-shared ring + cropBox + shared fence + DirectComposition present
    {
        WgcCapture ringCap;
        CHECK(ringCap.InitSharedRingOnly(adapter.Get(), up.Device(), 1280, 720));

        // Create a 1296x760 D3D11 texture with 8px left border and 32px titlebar, client area filled BGRA=(120,200,40,255)
        D3D11_TEXTURE2D_DESC td{};
        td.Width = 1296;
        td.Height = 760;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_IMMUTABLE;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

        std::vector<uint8_t> pixels(1296ULL * 760 * 4, 0);
        for (uint32_t y = 32; y < 752; ++y) {
            for (uint32_t x = 8; x < 1288; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1296 + x) * 4;
                pixels[idx + 0] = 120;
                pixels[idx + 1] = 200;
                pixels[idx + 2] = 40;
                pixels[idx + 3] = 255;
            }
        }
        D3D11_SUBRESOURCE_DATA initData{pixels.data(), 1296 * 4, 0};
        ComPtr<ID3D11Texture2D> src11;
        CHECK(SUCCEEDED(ringCap.D3D11Device()->CreateTexture2D(&td, &initData, &src11)));

        D3D11_BOX crop{8, 32, 0, 1288, 752, 1};
        UpscalerConfig cfg{};
        cfg.sharpness = 0.35f;
        cfg.aspectRatioLock = true;
        cfg.cursorScalingClip = true;

        bool ringPixelMatch = false;
        for (int f = 0; f < 6; ++f) {
            uint32_t slot = 0;
            ID3D12Resource* d12Tex = nullptr;
            uint64_t fv = 0;
            double copyMs = 0.0;
            CHECK(ringCap.CopyFromD3D11Texture(src11.Get(), crop, slot, d12Tex, fv, copyMs));
            WaitForSingleObject(up.WaitableSwapChainObject(), 100);
            GpuTimingResult timing{};
            const bool readback = (f == 5);
            CHECK(up.ProcessFrame(slot, d12Tex, 1280, 720, cfg, D3D12_RESOURCE_STATE_COMMON,
                ringCap.SharedFence(), fv, true, readback, nullptr, timing));
            if (readback) {
                std::vector<uint8_t> out;
                CHECK(up.ReadbackLastFrameBGRA(out));
                size_t mid = (static_cast<size_t>(540) * 1920 + 960) * 4;
                ringPixelMatch =
                    std::abs(static_cast<int>(out[mid + 0]) - 120) <= 4 &&
                    std::abs(static_cast<int>(out[mid + 1]) - 200) <= 4 &&
                    std::abs(static_cast<int>(out[mid + 2]) - 40) <= 4;
            }
        }
        CHECK(ringPixelMatch);
        std::printf("  [SharedRing+Overlay+DComp] 1280x720 cropped from 1296x760 -> 1080p match=%d\n",
            ringPixelMatch ? 1 : 0);
    }

    // Live WGC capture check when running on the active input desktop (or --require-wgc)
    if (IsRunningOnInputDesktop() || requireWgc) {
        WgcCapture wgc;
        CHECK(wgc.Init(adapter.Get(), up.Device(), target, false));
        UpscalerConfig cfg{};
        cfg.sharpness = 0.35f;
        cfg.aspectRatioLock = true;

        uint32_t capturedFrames = 0;
        uint32_t capW = 0, capH = 0;
        bool gotPixels = false;
        const DWORD tStart = GetTickCount();
        while (capturedFrames < 10 && (GetTickCount() - tStart) < 3000) {
            MSG msg{};
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            overlay.PumpMessages();
            uint32_t slot = 0;
            ID3D12Resource* tex = nullptr;
            uint32_t cw = 0, ch = 0;
            uint64_t fv = 0;
            bool hasValid = false;
            double copyMs = 0.0;
            if (wgc.AcquireLatestFrame(slot, tex, cw, ch, fv, hasValid, copyMs)) {
                capW = cw;
                capH = ch;
                GpuTimingResult timing{};
                const bool copyBack = (capturedFrames == 5);
                CHECK(up.ProcessFrame(slot, tex, cw, ch, cfg, D3D12_RESOURCE_STATE_COMMON,
                    wgc.SharedFence(), fv, true, copyBack, nullptr, timing));
                if (copyBack) {
                    std::vector<uint8_t> out;
                    CHECK(up.ReadbackLastFrameBGRA(out));
                    size_t mid = (static_cast<size_t>(540) * 1920 + 960) * 4;
                    gotPixels =
                        std::abs(static_cast<int>(out[mid + 0]) - 120) <= 6 &&
                        std::abs(static_cast<int>(out[mid + 1]) - 200) <= 6 &&
                        std::abs(static_cast<int>(out[mid + 2]) - 40) <= 6;
                }
                ++capturedFrames;
            } else {
                Sleep(5);
            }
        }
        std::printf("  [WGC Live] captured=%u frames, client=%ux%u, pixelMatch=%d\n",
            capturedFrames, capW, capH, gotPixels ? 1 : 0);
        CHECK(capturedFrames >= 6);
        CHECK(capW == 1280 && capH == 720);
        CHECK(gotPixels);
        wgc.Shutdown();
    } else {
        std::printf("  [INFO] Non-input sandbox desktop detected; live WGC session skipped (verified D3D11->D3D12 shared ring + WDA_EXCLUDEFROMCAPTURE + DComp)\n");
    }

    OverlayWindow::ReleaseCursorClip();
    up.Shutdown();
    overlay.Destroy();
    DestroyWindow(target);
}

void TestCursorGuardAndClip() {
    // 1. Cursor duplication guard: must NEVER bake OS cursor when visible, software cursor active, or bake disallowed
    CHECK(!ShouldEnableWgcCursorCapture(true,  false, true));
    CHECK(!ShouldEnableWgcCursorCapture(false, true,  true));
    CHECK(!ShouldEnableWgcCursorCapture(true,  true,  true));
    CHECK(!ShouldEnableWgcCursorCapture(false, false, false));
    CHECK(ShouldEnableWgcCursorCapture(false,  false, true));

    // 2. WgcCapture must clamp IsCursorCaptureEnabled to false even if caller passes true
    {
        ComPtr<IDXGIAdapter1> adapter;
        AdapterInfo info{};
        CHECK(SUCCEEDED(SelectAdapter(GpuPreferenceMode::Auto, nullptr, adapter, info)));
        D3D12Upscaler up;
        CHECK(up.Init(adapter.Get(), info, 1920, 1080, nullptr, false));

        WgcCapture cap;
        CHECK(cap.InitSharedRingOnly(adapter.Get(), up.Device(), 1280, 720));
        cap.SetCursorCaptureEnabled(true);
        CHECK(!cap.IsCursorCaptureEnabled());
        cap.SetCursorCaptureEnabled(false);
        CHECK(!cap.IsCursorCaptureEnabled());
        cap.Shutdown();
    }

    // 3. OverlayWindow cursor clip RAII & focus-loss release
    {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &DummyTestWndProc;
        wc.hInstance = GetModuleHandleW(nullptr);
        wc.lpszClassName = L"XeniphsCursorClipTestClass";
        RegisterClassExW(&wc);

        HWND dummy = CreateWindowExW(0, L"XeniphsCursorClipTestClass", L"ClipTest",
            WS_OVERLAPPEDWINDOW | WS_VISIBLE, 100, 100, 640, 480,
            nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
        CHECK(dummy != nullptr);

        OverlayWindow ov;
        CHECK(ov.Create(dummy));
        ov.UpdateCursorClip(false, dummy);
        CHECK(!ov.IsCursorClipped());

        // Focus loss / non-foreground dummy releases clip cleanly
        ov.UpdateCursorClip(true, nullptr);
        CHECK(!ov.IsCursorClipped());

        // Even if foreground check succeeds on active desktop, Destroy() releases ClipCursor cleanly
        ov.Destroy();
        CHECK(!ov.IsCursorClipped());

        RECT clipAfter{};
        CHECK(GetClipCursor(&clipAfter));
        CHECK((clipAfter.right - clipAfter.left) >= 1920 && (clipAfter.bottom - clipAfter.top) >= 1080);
        DestroyWindow(dummy);
    }
    std::printf("  [CursorGuard] IsCursorCaptureEnabled gating & RAII ClipCursor verified\n");
}

void TestSmaa1xBothGpus() {
    auto runSmaa = [&](GpuPreferenceMode mode, const char* label, double maxSmaaMs) {
        ComPtr<IDXGIAdapter1> adapter;
        AdapterInfo info{};
        CHECK(SUCCEEDED(SelectAdapter(mode, nullptr, adapter, info)));
        D3D12Upscaler up;
        CHECK(up.Init(adapter.Get(), info, 1920, 1080, nullptr, true));

        // 720p shallow-angle (14 deg) aliased white bar on dark slate
        const uint32_t srcW = 1280, srcH = 720;
        std::vector<uint8_t> src(static_cast<size_t>(srcW) * srcH * 4, 0);
        for (uint32_t y = 0; y < srcH; ++y) {
            for (uint32_t x = 0; x < srcW; ++x) {
                float d = (static_cast<float>(y) - 180.0f) - 0.25f * static_cast<float>(x);
                uint8_t v = (std::abs(d) < 12.0f) ? 240 : 20;
                size_t idx = (static_cast<size_t>(y) * srcW + x) * 4;
                src[idx + 0] = v; src[idx + 1] = v; src[idx + 2] = v; src[idx + 3] = 255;
            }
        }
        ID3D12Resource* tex = up.EnsureTestInputTexture(srcW, srcH, src.data());
        CHECK(tex != nullptr);

        UpscalerConfig cfgOff{};
        cfgOff.preset = UpscalePreset::FastEasu;
        cfgOff.aaMode = AntiAliasingMode::Off;
        cfgOff.sharpness = 0.0f;
        GpuTimingResult tOff{};
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfgOff, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, tOff));
        std::vector<uint8_t> outOff;
        CHECK(up.ReadbackLastFrameBGRA(outOff));

        UpscalerConfig cfgOn = cfgOff;
        cfgOn.aaMode = AntiAliasingMode::SmaaUltraSafe;
        GpuTimingResult tOn{};
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfgOn, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, tOn));
        std::vector<uint8_t> outOn16;
        CHECK(up.ReadbackLastFrameBGRA(outOn16));

        cfgOn.forceFp32 = true;
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfgOn, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, tOn));
        std::vector<uint8_t> outOn32;
        CHECK(up.ReadbackLastFrameBGRA(outOn32));
        cfgOn.forceFp32 = false;

        // Verify FP16 vs FP32 equivalence and count intermediate AA gray pixels along the diagonal edge
        int maxDelta = 0;
        int aaGraysOff = 0, aaGraysOn = 0;
        for (uint32_t y = 200; y < 850; ++y) {
            for (uint32_t x = 100; x < 1800; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
                maxDelta = std::max(maxDelta, std::abs(static_cast<int>(outOn16[idx]) - static_cast<int>(outOn32[idx])));
                if (outOff[idx] > 35 && outOff[idx] < 225) ++aaGraysOff;
                if (outOn16[idx] > 35 && outOn16[idx] < 225) ++aaGraysOn;
            }
        }
        CHECK(maxDelta <= 2);
        CHECK(aaGraysOn > aaGraysOff);

        // Verify Color Edge + 45-deg Diag + 1px Checkerboard Protection
        std::vector<uint8_t> colorSrc(static_cast<size_t>(srcW) * srcH * 4, 0);
        for (uint32_t y = 0; y < srcH; ++y) {
            for (uint32_t x = 0; x < srcW; ++x) {
                size_t idx = (static_cast<size_t>(y) * srcW + x) * 4;
                if (x >= 900 && y >= 500) {
                    // 1px checkerboard block (protected by micro-texture / crossing guard)
                    uint8_t v = ((x + y) & 1u) ? 230 : 25;
                    colorSrc[idx + 0] = v; colorSrc[idx + 1] = v; colorSrc[idx + 2] = v; colorSrc[idx + 3] = 255;
                } else if (x >= 900 && x < 1100 && y >= 100 && y < 300) {
                    // Sharp 90-degree white rectangle on dark background (straight walls must stay unblurred near corners)
                    bool inside = (x >= 950 && x < 1050 && y >= 150 && y < 250);
                    uint8_t v = inside ? 235 : 25;
                    colorSrc[idx + 0] = v; colorSrc[idx + 1] = v; colorSrc[idx + 2] = v; colorSrc[idx + 3] = 255;
                } else {
                    // Isoluminant blue vs orange-gold diagonal edge + 45-deg step
                    bool fg = (y < 360) ? ((static_cast<int>(y) - 180) > static_cast<int>(x) / 4) : (static_cast<int>(y) - 360 > static_cast<int>(x));
                    if (fg) {
                        // BGRA: orange-gold ~ luma 0.56
                        colorSrc[idx + 0] = 35; colorSrc[idx + 1] = 152; colorSrc[idx + 2] = 215; colorSrc[idx + 3] = 255;
                    } else {
                        // BGRA: cyan-blue ~ matched luma 0.56
                        colorSrc[idx + 0] = 235; colorSrc[idx + 1] = 165; colorSrc[idx + 2] = 20; colorSrc[idx + 3] = 255;
                    }
                }
            }
        }
        ID3D12Resource* cTex = up.EnsureTestInputTexture(srcW, srcH, colorSrc.data());
        CHECK(cTex != nullptr);
        CHECK(up.ProcessFrame(0, cTex, srcW, srcH, cfgOff, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, tOff));
        std::vector<uint8_t> cOff;
        CHECK(up.ReadbackLastFrameBGRA(cOff));
        CHECK(up.ProcessFrame(0, cTex, srcW, srcH, cfgOn, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, tOn));
        std::vector<uint8_t> cOn;
        CHECK(up.ReadbackLastFrameBGRA(cOn));

        int colorEdgeBlended = 0;
        int diag45Blended = 0;
        double chkDeltaSum = 0.0;
        uint32_t chkCount = 0;
        for (uint32_t y = 360; y < 465; ++y) {
            for (uint32_t x = 400; x < 700; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
                if (std::abs(static_cast<int>(cOn[idx + 2]) - static_cast<int>(cOff[idx + 2])) > 6) ++colorEdgeBlended;
            }
        }
        for (uint32_t y = 615; y < 855; ++y) {
            for (uint32_t x = 90; x < 300; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
                if (std::abs(static_cast<int>(cOn[idx + 2]) - static_cast<int>(cOff[idx + 2])) > 6) ++diag45Blended;
            }
        }
        for (uint32_t y = 800; y < 950; ++y) {
            for (uint32_t x = 1400; x < 1750; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
                chkDeltaSum += std::abs(static_cast<int>(cOn[idx]) - static_cast<int>(cOff[idx]));
                ++chkCount;
            }
        }
        const double chkMeanDelta = chkDeltaSum / std::max<uint32_t>(1, chkCount);
        double wallDeltaSum = 0.0;
        uint32_t wallCount = 0;
        for (uint32_t y = 240; y <= 270; ++y) {
            for (uint32_t x = 1420; x <= 1430; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
                wallDeltaSum += std::abs(static_cast<int>(cOn[idx]) - static_cast<int>(cOff[idx]));
                ++wallCount;
            }
        }
        const double wallMeanDelta = wallDeltaSum / std::max<uint32_t>(1, wallCount);
        CHECK(colorEdgeBlended > 20);
        CHECK(diag45Blended > 20);
        CHECK(chkMeanDelta < 12.0);
        CHECK(wallMeanDelta < 2.0);

        tex = up.EnsureTestInputTexture(srcW, srcH, src.data());

        // Warmed-up 120-frame isolated SMAA timing
        double sumSmaa = 0.0;
        uint32_t cnt = 0;
        for (int f = 0; f < 140; ++f) {
            CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfgOn, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, false, nullptr, tOn));
            if (f >= 20) {
                sumSmaa += tOn.smaaMs;
                ++cnt;
            }
        }
        up.WaitIdle();
        const double avgSmaa = sumSmaa / std::max<uint32_t>(1, cnt);
        std::printf("  [SMAA Ultra-Safe %s] avg=%.3f ms (budget<=%.2f ms), aaGrays Off=%d -> On=%d, colorBlended=%d, diag45=%d, chkDelta=%.2f, wallDelta=%.2f, FP16vs32 maxDelta=%d\n",
            label, avgSmaa, maxSmaaMs, aaGraysOff, aaGraysOn, colorEdgeBlended, diag45Blended, chkMeanDelta, wallMeanDelta, maxDelta);
        CHECK(avgSmaa > 0.0 && avgSmaa <= maxSmaaMs);
    };
    runSmaa(GpuPreferenceMode::Auto, "Iris Xe", 1.20);
    runSmaa(GpuPreferenceMode::DiscreteGpu, "GTX 1650", 1.20);
}

void TestGameDetailCnnBothGpus() {
    auto runCnn = [&](GpuPreferenceMode mode, const char* label, double maxTotalMs, double maxMemMB) {
        ComPtr<IDXGIAdapter1> adapter;
        AdapterInfo info{};
        CHECK(SUCCEEDED(SelectAdapter(mode, nullptr, adapter, info)));
        D3D12Upscaler up;
        CHECK(up.Init(adapter.Get(), info, 1920, 1080, nullptr, true));
        CHECK(up.SupportsNativeFp16());

        const uint32_t srcW = 1280, srcH = 720;
        std::vector<uint8_t> src(static_cast<size_t>(srcW) * srcH * 4, 0);

        // 1. Flat gray (128) check in FP16
        for (size_t i = 0; i < src.size(); i += 4) {
            src[i + 0] = 128; src[i + 1] = 128; src[i + 2] = 128; src[i + 3] = 255;
        }
        ID3D12Resource* tex = up.EnsureTestInputTexture(srcW, srcH, src.data());
        CHECK(tex != nullptr);

        UpscalerConfig cfg{};
        cfg.preset = UpscalePreset::GameDetailCnn;
        cfg.aaMode = AntiAliasingMode::SmaaUltraSafe;
        cfg.sharpness = 0.35f;
        cfg.forceFp32 = false;

        GpuTimingResult timing{};
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));
        std::vector<uint8_t> out16;
        CHECK(up.ReadbackLastFrameBGRA(out16));
        int maxGrayErr = 0;
        for (size_t i = 0; i < out16.size(); i += 4) {
            maxGrayErr = std::max(maxGrayErr, std::abs(static_cast<int>(out16[i]) - 128));
            maxGrayErr = std::max(maxGrayErr, std::abs(static_cast<int>(out16[i + 1]) - 128));
            maxGrayErr = std::max(maxGrayErr, std::abs(static_cast<int>(out16[i + 2]) - 128));
        }
        CHECK(maxGrayErr <= 2);

        // 2. Centered box + fine edge pattern: FP16 vs FP32 equivalence & center alignment
        for (uint32_t y = 0; y < srcH; ++y) {
            for (uint32_t x = 0; x < srcW; ++x) {
                uint8_t v = (x >= 320 && x < 960 && y >= 180 && y < 540) ? 235 : 20;
                size_t idx = (static_cast<size_t>(y) * srcW + x) * 4;
                src[idx + 0] = v; src[idx + 1] = v; src[idx + 2] = v; src[idx + 3] = 255;
            }
        }
        tex = up.EnsureTestInputTexture(srcW, srcH, src.data());
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));
        CHECK(up.ReadbackLastFrameBGRA(out16));

        cfg.forceFp32 = true;
        std::vector<uint8_t> out32;
        CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));
        CHECK(up.ReadbackLastFrameBGRA(out32));
        cfg.forceFp32 = false;

        int maxDelta = 0;
        double sumDelta = 0.0, sumX = 0.0, sumY = 0.0, cntW = 0.0;
        for (uint32_t y = 0; y < 1080; ++y) {
            for (uint32_t x = 0; x < 1920; ++x) {
                size_t idx = (static_cast<size_t>(y) * 1920 + x) * 4;
                for (int c = 0; c < 3; ++c) {
                    int d = std::abs(static_cast<int>(out16[idx + c]) - static_cast<int>(out32[idx + c]));
                    maxDelta = std::max(maxDelta, d);
                    sumDelta += d;
                }
                if (out16[idx] > 128) {
                    sumX += x; sumY += y; cntW += 1.0;
                }
            }
        }
        const double meanDelta = sumDelta / (1920.0 * 1080.0 * 3.0);
        const double cx = sumX / std::max(1.0, cntW);
        const double cy = sumY / std::max(1.0, cntW);
        CHECK(maxDelta <= 4);
        CHECK(meanDelta < 0.8);
        CHECK(std::abs(cx - 959.5) < 0.5 && std::abs(cy - 539.5) < 0.5);

        // 3. Warmed-up 120-frame SMAA 1x + Game Detail CNN FP16 + RCAS GPU budget check
        double sumGpu = 0.0, sumSmaa = 0.0, peakMem = 0.0;
        uint32_t cnt = 0;
        for (int f = 0; f < 140; ++f) {
            CHECK(up.ProcessFrame(0, tex, srcW, srcH, cfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, false, "CNN HUD", timing));
            if (f >= 20) {
                sumGpu += timing.gpuUpscaleMs;
                sumSmaa += timing.smaaMs;
                peakMem = std::max(peakMem, timing.localMemMB + timing.sharedMemMB);
                ++cnt;
            }
        }
        up.WaitIdle();
        const double avgGpu = sumGpu / std::max<uint32_t>(1, cnt);
        const double avgSmaa = sumSmaa / std::max<uint32_t>(1, cnt);
        std::printf("  [SMAA+CNN+RCAS %s] total=%.3f ms (budget<=%.1f, smaa=%.3f ms), peakMem=%.2f MB (budget<=%.0f), FP16vs32 maxDelta=%d\n",
            label, avgGpu, maxTotalMs, avgSmaa, peakMem, maxMemMB, maxDelta);
        CHECK(avgGpu > 0.0 && avgGpu <= maxTotalMs);
        CHECK(peakMem <= maxMemMB);
    };
    runCnn(GpuPreferenceMode::Auto, "Iris Xe", 6.5, 180.0);
    runCnn(GpuPreferenceMode::DiscreteGpu, "GTX 1650", 4.5, 220.0);
}

void TestLiveTunerAndPresets() {
    // 1. JSON round-trip check
    UpscalerConfig src{};
    src.preset = UpscalePreset::FastEasu;
    src.aaMode = AntiAliasingMode::SmaaFast;
    src.sharpness = 0.72f;
    src.tuning.rcasMaxLobe = 0.225f;
    src.tuning.rcasHighContrastGuard = 0.30f;
    src.tuning.rcasNoiseSuppression = 0.25f;
    src.tuning.cnnResidualStrength = 1.65f;
    src.tuning.cnnEasuBlendScale = 0.45f;
    src.tuning.cnnTextGuardStrength = 0.80f;
    src.tuning.cnnAntiRinging = 0.60f;
    src.tuning.smaaOverride = true;
    src.tuning.smaaThreshold = 0.05f;
    src.tuning.smaaMaxSearchSteps = 32;
    src.tuning.smaaMaxDiagSteps = 12;
    src.tuning.smaaAaGuard = 0.50f;
    src.tuning.smaaUiProtect = 0.40f;
    src.tuning.bypassUpscaler = true;
    src.tuning.splitMode = SplitCompareMode::Nearest;
    src.tuning.splitPosition = 0.62f;

    const std::string json = SerializeConfigToJson(src);
    UpscalerConfig dst{};
    CHECK(DeserializeConfigFromJson(json, dst));
    CHECK(dst.preset == src.preset);
    CHECK(dst.aaMode == src.aaMode);
    CHECK(std::abs(dst.sharpness - src.sharpness) < 1e-3f);
    CHECK(std::abs(dst.tuning.rcasMaxLobe - src.tuning.rcasMaxLobe) < 1e-3f);
    CHECK(std::abs(dst.tuning.cnnResidualStrength - src.tuning.cnnResidualStrength) < 1e-3f);
    CHECK(dst.tuning.smaaOverride == true);
    CHECK(dst.tuning.smaaMaxSearchSteps == 32);
    CHECK(dst.tuning.smaaMaxDiagSteps == 12);
    CHECK(dst.tuning.bypassUpscaler == true);
    CHECK(dst.tuning.splitMode == SplitCompareMode::Nearest);
    CHECK(std::abs(dst.tuning.splitPosition - 0.62f) < 1e-3f);

    // 2. GPU Split-Screen A/B divider & Bypass execution check on Iris Xe
    ComPtr<IDXGIAdapter1> adapter;
    AdapterInfo info{};
    CHECK(SUCCEEDED(SelectAdapter(GpuPreferenceMode::Auto, nullptr, adapter, info)));

    D3D12Upscaler up;
    CHECK(up.Init(adapter.Get(), info, 1920, 1080, nullptr, true));

    const uint32_t srcW = 1280, srcH = 720;
    std::vector<uint8_t> img(static_cast<size_t>(srcW) * srcH * 4, 255);
    for (uint32_t y = 0; y < srcH; ++y) {
        for (uint32_t x = 0; x < srcW; ++x) {
            size_t idx = (static_cast<size_t>(y) * srcW + x) * 4;
            img[idx + 0] = 40;
            img[idx + 1] = 80;
            img[idx + 2] = 120;
            img[idx + 3] = 255;
        }
    }
    ID3D12Resource* tex = up.EnsureTestInputTexture(srcW, srcH, img.data());
    CHECK(tex != nullptr);

    UpscalerConfig splitCfg{};
    splitCfg.tuning.splitMode = SplitCompareMode::Bilinear;
    splitCfg.tuning.splitPosition = 0.50f;
    GpuTimingResult timing{};
    CHECK(up.ProcessFrame(0, tex, srcW, srcH, splitCfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));

    std::vector<uint8_t> outBgra;
    CHECK(up.ReadbackLastFrameBGRA(outBgra));
    // Divider line at x = 960 (0.5 * 1920) should be cyan (R~51, G~242, B~255)
    size_t divIdx = (static_cast<size_t>(540) * 1920 + 960) * 4;
    CHECK(outBgra[divIdx + 0] > 230 && outBgra[divIdx + 1] > 220 && outBgra[divIdx + 2] < 80);

    // Bypass mode should preserve flat color without error
    UpscalerConfig bypassCfg{};
    bypassCfg.tuning.bypassUpscaler = true;
    CHECK(up.ProcessFrame(0, tex, srcW, srcH, bypassCfg, D3D12_RESOURCE_STATE_COMMON, nullptr, 0, false, true, nullptr, timing));
    CHECK(up.ReadbackLastFrameBGRA(outBgra));
    CHECK(std::abs(static_cast<int>(outBgra[divIdx + 0]) - 40) <= 2);
    CHECK(std::abs(static_cast<int>(outBgra[divIdx + 1]) - 80) <= 2);
    CHECK(std::abs(static_cast<int>(outBgra[divIdx + 2]) - 120) <= 2);
}

} // namespace

int main(int argc, char** argv) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::single_threaded);

    std::string filter;
    bool requireWgc = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--filter=", 9) == 0) {
            filter = argv[i] + 9;
        } else if (std::strcmp(argv[i], "--require-wgc") == 0) {
            requireWgc = true;
        }
    }

    if (FilterMatches(filter, "math")) TestMathAndRects();
    if (FilterMatches(filter, "gpu")) TestGpuSelector();
    if (FilterMatches(filter, "metrics")) TestMetricsRecorder();
    if (FilterMatches(filter, "upscaler")) TestUpscalerBothGpus();
    if (FilterMatches(filter, "smaa")) TestSmaa1xBothGpus();
    if (FilterMatches(filter, "cnn")) TestGameDetailCnnBothGpus();
    if (FilterMatches(filter, "wgc")) TestWgcAndOverlay(requireWgc);
    if (FilterMatches(filter, "cursor")) TestCursorGuardAndClip();
    if (FilterMatches(filter, "tuner")) TestLiveTunerAndPresets();

    std::printf("Unit test assertions: %d passed, %d failed\n", gPass, gFail);
    return (gFail == 0) ? 0 : 1;
}
