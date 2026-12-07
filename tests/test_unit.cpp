#include "common/types.h"
#include "common/gpu_selector.h"
#include "common/metrics.h"
#include "upscaler/d3d12_upscaler.h"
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

} // namespace

int main(int argc, char** argv) {
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--filter=", 9) == 0) {
            filter = argv[i] + 9;
        }
    }

    if (FilterMatches(filter, "math")) TestMathAndRects();
    if (FilterMatches(filter, "gpu")) TestGpuSelector();
    if (FilterMatches(filter, "metrics")) TestMetricsRecorder();
    if (FilterMatches(filter, "upscaler")) TestUpscalerBothGpus();

    std::printf("Unit test assertions: %d passed, %d failed\n", gPass, gFail);
    return (gFail == 0) ? 0 : 1;
}
