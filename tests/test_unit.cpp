#include "common/types.h"
#include "common/gpu_selector.h"
#include "common/metrics.h"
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
    // Aspect-ratio lock: 1280x720 -> 1920x1080 fills 1920x1080
    RectI r1 = ComputeAspectDestRect(1280, 720, 1920, 1080, true);
    CHECK(r1.x == 0 && r1.y == 0 && r1.width == 1920 && r1.height == 1080);

    // 4:3 (960x720) -> 1920x1080 pillarboxed (1440x1080 centered at x=240)
    RectI r2 = ComputeAspectDestRect(960, 720, 1920, 1080, true);
    CHECK(r2.x == 240 && r2.y == 0 && r2.width == 1440 && r2.height == 1080);

    // Unlocked fills entire output
    RectI r3 = ComputeAspectDestRect(960, 720, 1920, 1080, false);
    CHECK(r3.x == 0 && r3.y == 0 && r3.width == 1920 && r3.height == 1080);

    // Client crop box at physical 125% DPI coords (e.g., DWM frame has 8px border, 32px titlebar)
    RECT dwm{100, 100, 100 + 1296, 100 + 760};
    RECT client{108, 132, 108 + 1280, 132 + 720};
    D3D11_BOX box{};
    uint32_t cw = 0, ch = 0;
    CHECK(ComputeClientCropBox(dwm, client, 1296, 760, box, cw, ch));
    CHECK(box.left == 8 && box.top == 32 && cw == 1280 && ch == 720);

    // Minimized / 0x0 rect returns false cleanly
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

    // Verify D3D12 device creation & FP16 check on both adapters
    ComPtr<ID3D12Device> devI, devD;
    CHECK(SUCCEEDED(D3D12CreateDevice(igpu.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&devI))));
    CHECK(SUCCEEDED(D3D12CreateDevice(dgpu.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&devD))));
    bool fp16I = CheckNativeFp16Support(devI.Get());
    bool fp16D = CheckNativeFp16Support(devD.Get());
    std::printf("  FP16 support: iGPU=%d, dGPU=%d\n", fp16I ? 1 : 0, fp16D ? 1 : 0);
    CHECK(fp16I);
    CHECK(fp16D);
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

    std::printf("Unit test assertions: %d passed, %d failed\n", gPass, gFail);
    return (gFail == 0) ? 0 : 1;
}
