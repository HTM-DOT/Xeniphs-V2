#pragma once

#include "common/types.h"
#include "upscaler/d3d12_upscaler.h"
#include "upscaler/overlay_window.h"
#include "upscaler/wgc_capture.h"
#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace xeniphs {

struct LiveTelemetry {
    bool active = false;
    bool fp16Active = false;
    double fps = 0.0;
    double gpuMs = 0.0;
    double p99FrameMs = 0.0;
    std::string adapterName;
    std::string lastError;
};

class UpscaleSession {
public:
    static constexpr UINT WM_APP_SESSION_STOPPED = WM_APP + 101;

    UpscaleSession() = default;
    ~UpscaleSession();

    UpscaleSession(const UpscaleSession&) = delete;
    UpscaleSession& operator=(const UpscaleSession&) = delete;

    bool Start(HWND targetHwnd, const UpscalerConfig& cfg, HWND notifyHwnd = nullptr);
    void Stop();

    bool IsActive() const { return running_.load(std::memory_order_acquire); }
    void UpdateConfig(const UpscalerConfig& cfg);
    LiveTelemetry GetTelemetry() const;

private:
    void WorkerMain(HWND targetHwnd, UpscalerConfig initialCfg, HWND notifyHwnd);

    std::atomic<bool> stopRequested_{false};
    std::atomic<bool> running_{false};
    std::thread worker_;

    mutable std::mutex cfgMutex_;
    UpscalerConfig liveCfg_{};

    mutable std::mutex telemMutex_;
    LiveTelemetry telemetry_{};
};

} // namespace xeniphs
