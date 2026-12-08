#include "upscaler/upscale_session.h"
#include "common/gpu_selector.h"

#include <avrt.h>
#include <mmsystem.h>
#include <winrt/Windows.Foundation.h>
#include <algorithm>
#include <array>
#include <cstdio>

using Microsoft::WRL::ComPtr;

namespace xeniphs {

namespace {

struct MmcssGuard {
    HANDLE taskHandle = nullptr;
    bool timerRaised = false;
    DWORD prevProcClass = 0;
    int prevThreadPrio = 0;

    MmcssGuard() {
        prevProcClass = GetPriorityClass(GetCurrentProcess());
        SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
        prevThreadPrio = GetThreadPriority(GetCurrentThread());
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        DWORD taskIdx = 0;
        taskHandle = AvSetMmThreadCharacteristicsW(L"Games", &taskIdx);
        timerRaised = (timeBeginPeriod(1) == TIMERR_NOERROR);
    }
    ~MmcssGuard() {
        if (timerRaised) timeEndPeriod(1);
        if (taskHandle) AvRevertMmThreadCharacteristics(taskHandle);
        if (prevThreadPrio != THREAD_PRIORITY_ERROR_RETURN) SetThreadPriority(GetCurrentThread(), prevThreadPrio);
        if (prevProcClass != 0) SetPriorityClass(GetCurrentProcess(), prevProcClass);
    }
};

} // namespace

UpscaleSession::~UpscaleSession() {
    Stop();
}

bool UpscaleSession::Start(HWND targetHwnd, const UpscalerConfig& cfg, HWND notifyHwnd) {
    Stop();
    if (!targetHwnd || !IsWindow(targetHwnd)) return false;

    {
        std::lock_guard<std::mutex> lk(cfgMutex_);
        liveCfg_ = cfg;
    }
    {
        std::lock_guard<std::mutex> lk(telemMutex_);
        telemetry_ = LiveTelemetry{};
        telemetry_.active = true;
    }

    stopRequested_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    worker_ = std::thread(&UpscaleSession::WorkerMain, this, targetHwnd, cfg, notifyHwnd);
    return true;
}

void UpscaleSession::Stop() {
    stopRequested_.store(true, std::memory_order_release);
    if (worker_.joinable()) {
        worker_.join();
    }
    running_.store(false, std::memory_order_release);
    OverlayWindow::ReleaseCursorClip();
}

void UpscaleSession::UpdateConfig(const UpscalerConfig& cfg) {
    std::lock_guard<std::mutex> lk(cfgMutex_);
    liveCfg_ = cfg;
}

LiveTelemetry UpscaleSession::GetTelemetry() const {
    std::lock_guard<std::mutex> lk(telemMutex_);
    return telemetry_;
}

void UpscaleSession::WorkerMain(HWND targetHwnd, UpscalerConfig initialCfg, HWND notifyHwnd) {
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    MmcssGuard mmcss;

    auto setErrorAndNotify = [&](const char* err) {
        {
            std::lock_guard<std::mutex> lk(telemMutex_);
            telemetry_.active = false;
            telemetry_.lastError = err ? err : "";
        }
        running_.store(false, std::memory_order_release);
        OverlayWindow::ReleaseCursorClip();
        if (notifyHwnd && IsWindow(notifyHwnd)) {
            PostMessageW(notifyHwnd, WM_APP_SESSION_STOPPED, 0, 0);
        }
    };

    ComPtr<IDXGIAdapter1> adapter;
    AdapterInfo adapterInfo{};
    const LUID* pLuid = (initialCfg.gpuMode == GpuPreferenceMode::ExplicitLuid) ? &initialCfg.explicitLuid : nullptr;
    if (FAILED(SelectAdapter(initialCfg.gpuMode, pLuid, adapter, adapterInfo))) {
        setErrorAndNotify("Failed to select DXGI GPU adapter");
        return;
    }

    OverlayWindow overlay;
    if (!overlay.Create(targetHwnd)) {
        setErrorAndNotify("Failed to create WDA_EXCLUDEFROMCAPTURE overlay window");
        return;
    }

    D3D12Upscaler upscaler;
    if (!upscaler.Init(adapter.Get(), adapterInfo, overlay.Width(), overlay.Height(), overlay.Hwnd(), false)) {
        setErrorAndNotify("Failed to initialize D3D12 upscaler & DirectComposition swap chain");
        return;
    }

    WgcCapture wgc;
    if (!wgc.Init(adapter.Get(), upscaler.Device(), targetHwnd, false)) {
        setErrorAndNotify("Failed to start Windows Graphics Capture on target window");
        return;
    }

    const std::string shortAdapter = adapterInfo.isIntegrated ? "Iris Xe" :
        (adapterInfo.isDiscrete ? "GTX 1650" : WideToUtf8(adapterInfo.description));
    const bool fp16 = upscaler.SupportsNativeFp16() && !initialCfg.forceFp32;

    {
        std::lock_guard<std::mutex> lk(telemMutex_);
        telemetry_.adapterName = WideToUtf8(adapterInfo.description);
        telemetry_.fp16Active = fp16;
    }

    // Zero-alloc rolling telemetry ring
    std::array<double, 64> frameRing{};
    std::array<double, 64> sortedRing{};
    uint32_t ringCount = 0;
    uint32_t ringHead = 0;
    char hudBuf[128]{};

    LARGE_INTEGER qpf{}, lastTick{};
    QueryPerformanceFrequency(&qpf);
    QueryPerformanceCounter(&lastTick);
    const double qpcMs = 1000.0 / static_cast<double>(std::max<LONGLONG>(1, qpf.QuadPart));

    uint32_t lastSlot = 0;
    ID3D12Resource* lastTex = nullptr;
    uint32_t lastW = 0, lastH = 0;
    uint64_t lastFence = 0;
    bool hasValidFrame = false;

    while (!stopRequested_.load(std::memory_order_acquire)) {
        if (!IsWindow(targetHwnd) || wgc.IsTargetClosed()) {
            break;
        }

        overlay.PumpMessages();

        UpscalerConfig cfg{};
        {
            std::lock_guard<std::mutex> lk(cfgMutex_);
            cfg = liveCfg_;
        }

        const bool osCursorVisible = QueryOsCursorShowing();
        const bool wgcCursor = ShouldEnableWgcCursorCapture(osCursorVisible, true, false);
        if (wgc.IsCursorCaptureEnabled() != wgcCursor) {
            wgc.SetCursorCaptureEnabled(wgcCursor);
        }
        overlay.UpdateCursorClip(cfg.cursorScalingClip, targetHwnd);

        HANDLE waitable = upscaler.WaitableSwapChainObject();
        if (waitable) {
            WaitForSingleObject(waitable, 50);
        }

        uint32_t slot = 0;
        ID3D12Resource* tex = nullptr;
        uint32_t cw = 0, ch = 0;
        uint64_t fv = 0;
        bool valid = false;
        double copyMs = 0.0;
        if (wgc.AcquireLatestFrame(slot, tex, cw, ch, fv, valid, copyMs)) {
            lastSlot = slot;
            lastTex = tex;
            lastW = cw;
            lastH = ch;
            lastFence = fv;
            hasValidFrame = true;
        } else if (valid && tex != nullptr) {
            lastSlot = slot;
            lastTex = tex;
            lastW = cw;
            lastH = ch;
            lastFence = fv;
            hasValidFrame = true;
        }

        if (hasValidFrame && lastTex && lastW > 0 && lastH > 0) {
            GpuTimingResult timing{};
            upscaler.ProcessFrame(
                lastSlot,
                lastTex,
                lastW,
                lastH,
                cfg,
                D3D12_RESOURCE_STATE_COMMON,
                wgc.SharedFence(),
                lastFence,
                true,
                false,
                cfg.showHud ? hudBuf : nullptr,
                timing);

            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            const double dtMs = static_cast<double>(now.QuadPart - lastTick.QuadPart) * qpcMs;
            lastTick = now;

            frameRing[ringHead] = dtMs;
            ringHead = (ringHead + 1) % 64;
            if (ringCount < 64) ++ringCount;

            double sumDt = 0.0;
            for (uint32_t i = 0; i < ringCount; ++i) {
                sumDt += frameRing[i];
                sortedRing[i] = frameRing[i];
            }
            std::sort(sortedRing.begin(), sortedRing.begin() + ringCount);
            const double avgMs = sumDt / static_cast<double>(ringCount);
            const double fps = (avgMs > 0.0) ? (1000.0 / avgMs) : 0.0;
            const size_t p99Idx = static_cast<size_t>(std::min<uint32_t>(ringCount - 1, static_cast<uint32_t>(0.99 * (ringCount - 1))));
            const double p99Ms = sortedRing[p99Idx];

            const char* aaTag = (cfg.aaMode == AntiAliasingMode::SmaaUltraSafe) ? "+SMAA"
                              : ((cfg.aaMode == AntiAliasingMode::SmaaFast) ? "+SMAA-F" : "");
            const char* cmpTag = cfg.tuning.bypassUpscaler ? " [BYPASS]"
                               : (cfg.tuning.splitMode == SplitCompareMode::Bilinear ? " [SPLIT-BI]"
                               : (cfg.tuning.splitMode == SplitCompareMode::Nearest  ? " [SPLIT-NN]" : ""));
            std::string modeTag = std::string(cfg.preset == UpscalePreset::GameDetailCnn ? "CNN" : "EASU") + aaTag + cmpTag;

            std::snprintf(hudBuf, sizeof(hudBuf), "%s %s %s | %5.1f FPS | GPU %.2fms | p99 %.2fms",
                shortAdapter.c_str(),
                (upscaler.SupportsNativeFp16() && !cfg.forceFp32) ? "FP16" : "FP32",
                modeTag.c_str(),
                fps,
                timing.gpuUpscaleMs,
                p99Ms);

            if ((ringHead & 7) == 0) {
                std::lock_guard<std::mutex> lk(telemMutex_);
                telemetry_.fps = fps;
                telemetry_.gpuMs = timing.gpuUpscaleMs;
                telemetry_.p99FrameMs = p99Ms;
                telemetry_.fp16Active = upscaler.SupportsNativeFp16() && !cfg.forceFp32;
            }
        } else {
            Sleep(2);
        }
    }

    wgc.Shutdown();
    upscaler.Shutdown();
    overlay.Destroy();
    setErrorAndNotify(nullptr);
}

} // namespace xeniphs
