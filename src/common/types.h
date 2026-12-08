#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <d3d11_4.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace xeniphs {

enum class GpuPreferenceMode : uint32_t {
    Auto = 0,
    IntegratedGpu = 1,
    DiscreteGpu = 2,
    ExplicitLuid = 3,
};

enum class UpscalePreset : uint32_t {
    FastEasu = 0,
    GameDetailCnn = 1,
};

enum class AntiAliasingMode : uint32_t {
    Off = 0,
    SmaaUltraSafe = 1, // Default: color edges, 32 ortho / 16 diag, corner rounding 0.15, UI/text/texture mask
    SmaaFast = 2,      // Lighter: color edges, 16 ortho / 8 diag, corner rounding 0.20, UI/text/texture mask
};

enum class SplitCompareMode : uint32_t {
    Off = 0,
    Bilinear = 1,
    Nearest = 2,
};

struct LiveTuningParams {
    // SMAA manual override (when false, uses AntiAliasingMode preset defaults)
    bool smaaOverride = false;
    float smaaThreshold = 0.08f;        // [0.02, 0.30]
    float smaaCornerRounding = 0.15f;   // [0.00, 1.00]
    uint32_t smaaMaxSearchSteps = 24;   // [4, 32]
    uint32_t smaaMaxDiagSteps = 8;      // [0, 16]
    float smaaAaGuard = 1.0f;           // [0.0, 2.0] (0 = off, 1 = default)
    float smaaUiProtect = 1.0f;         // [0.0, 1.0] (0 = off, 1 = default)

    // CNN / EASU reconstruction
    float cnnResidualStrength = 1.0f;   // [0.0, 2.5]
    float cnnEasuBlendScale = 1.0f;     // [0.0, 2.0]
    float cnnTextGuardStrength = 1.0f;  // [0.0, 1.0]
    float cnnAntiRinging = 1.0f;        // [0.0, 1.0]

    // RCAS sharpening
    float rcasMaxLobe = 0.1875f;        // [0.05, 0.25]
    float rcasHighContrastGuard = 0.55f;// [0.0, 1.0]
    float rcasNoiseSuppression = 0.50f; // [0.0, 1.0]

    // Live comparison
    bool bypassUpscaler = false;
    SplitCompareMode splitMode = SplitCompareMode::Off;
    float splitPosition = 0.50f;        // [0.05, 0.95]
};

struct UpscalerConfig {
    GpuPreferenceMode gpuMode = GpuPreferenceMode::Auto;
    LUID explicitLuid{0, 0};
    UpscalePreset preset = UpscalePreset::GameDetailCnn;
    AntiAliasingMode aaMode = AntiAliasingMode::SmaaUltraSafe;
    float sharpness = 0.35f;        // [0.0, 1.0]
    bool aspectRatioLock = true;
    bool cursorScalingClip = true;
    bool showHud = false;
    bool forceFp32 = false;
    uint32_t scaleDelaySeconds = 0; // 0, 3, 5
    LiveTuningParams tuning{};
};

// Never bake the OS cursor into the WGC frame when the live OS cursor is visible on top of the
// click-through overlay or when the target game draws its own software cursor in-frame (e.g., Roblox).
inline bool ShouldEnableWgcCursorCapture(
    bool osCursorVisible,
    bool targetUsesSoftwareCursor,
    bool allowOsCursorBake)
{
    if (!allowOsCursorBake || osCursorVisible || targetUsesSoftwareCursor) {
        return false;
    }
    return true;
}

inline bool QueryOsCursorShowing() {
    CURSORINFO ci{};
    ci.cbSize = sizeof(ci);
    return GetCursorInfo(&ci) && ((ci.flags & CURSOR_SHOWING) != 0);
}

struct AdapterInfo {
    std::wstring description;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    LUID luid{0, 0};
    uint64_t dedicatedVideoMemory = 0;
    uint64_t sharedSystemMemory = 0;
    bool isIntegrated = false;
    bool isDiscrete = false;
    uint32_t enumOrder = 0;
};

struct RectI {
    int32_t x = 0;
    int32_t y = 0;
    int32_t width = 0;
    int32_t height = 0;
};

struct FrameTimingSample {
    uint32_t frameIndex = 0;
    double frameTimeMs = 0.0;
    double gpuUpscaleMs = 0.0;
    double crossGpuCopyMs = 0.0;
    double localMemMB = 0.0;
    double sharedMemMB = 0.0;
    double cpuPercent = 0.0;
};

struct PerfSummary {
    uint32_t frameCount = 0;
    double avgFps = 0.0;
    double avgFrameTimeMs = 0.0;
    double p99FrameTimeMs = 0.0;
    double maxFrameTimeMs = 0.0;
    uint32_t framesOver20Ms = 0;
    double avgGpuUpscaleMs = 0.0;
    double p99GpuUpscaleMs = 0.0;
    double avgCrossGpuCopyMs = 0.0;
    double p99CrossGpuCopyMs = 0.0;
    double peakLocalMemMB = 0.0;
    double peakSharedMemMB = 0.0;
    double peakTotalGpuMemMB = 0.0;
    double avgCpuPercent = 0.0;
};

inline RectI ComputeAspectDestRect(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, bool lockAspect) {
    if (srcW == 0 || srcH == 0 || dstW == 0 || dstH == 0) {
        return RectI{0, 0, static_cast<int32_t>(dstW), static_cast<int32_t>(dstH)};
    }
    if (!lockAspect) {
        return RectI{0, 0, static_cast<int32_t>(dstW), static_cast<int32_t>(dstH)};
    }
    const double srcAspect = static_cast<double>(srcW) / static_cast<double>(srcH);
    const double dstAspect = static_cast<double>(dstW) / static_cast<double>(dstH);
    int32_t outW = static_cast<int32_t>(dstW);
    int32_t outH = static_cast<int32_t>(dstH);
    if (dstAspect > srcAspect) {
        outW = static_cast<int32_t>(std::lround(static_cast<double>(dstH) * srcAspect));
    } else if (dstAspect < srcAspect) {
        outH = static_cast<int32_t>(std::lround(static_cast<double>(dstW) / srcAspect));
    }
    outW = std::clamp(outW, 1, static_cast<int32_t>(dstW));
    outH = std::clamp(outH, 1, static_cast<int32_t>(dstH));
    const int32_t offX = (static_cast<int32_t>(dstW) - outW) / 2;
    const int32_t offY = (static_cast<int32_t>(dstH) - outH) / 2;
    return RectI{offX, offY, outW, outH};
}

inline bool ComputeClientCropBox(
    const RECT& windowRectDwm,
    const RECT& clientScreenRect,
    uint32_t texW,
    uint32_t texH,
    D3D11_BOX& outBox,
    uint32_t& outWidth,
    uint32_t& outHeight)
{
    outWidth = 0;
    outHeight = 0;
    if (texW == 0 || texH == 0) {
        return false;
    }
    const LONG cw = clientScreenRect.right - clientScreenRect.left;
    const LONG ch = clientScreenRect.bottom - clientScreenRect.top;
    if (cw <= 0 || ch <= 0) {
        return false;
    }

    const LONG left = std::max<LONG>(0, clientScreenRect.left - windowRectDwm.left);
    const LONG top = std::max<LONG>(0, clientScreenRect.top - windowRectDwm.top);
    const LONG right = std::min<LONG>(static_cast<LONG>(texW), left + cw);
    const LONG bottom = std::min<LONG>(static_cast<LONG>(texH), top + ch);
    if (right <= left || bottom <= top) {
        return false;
    }

    outBox.left = static_cast<UINT>(left);
    outBox.top = static_cast<UINT>(top);
    outBox.front = 0;
    outBox.right = static_cast<UINT>(right);
    outBox.bottom = static_cast<UINT>(bottom);
    outBox.back = 1;
    outWidth = static_cast<uint32_t>(right - left);
    outHeight = static_cast<uint32_t>(bottom - top);
    return true;
}

inline std::string WideToUtf8(const std::wstring& w) {
    if (w.empty()) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), needed, nullptr, nullptr);
    return out;
}

inline std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

inline bool HrOk(HRESULT hr, const char* context = nullptr) {
    if (SUCCEEDED(hr)) return true;
    if (context) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "[Xeniphs] HRESULT failed (0x%08X) at %s\n", static_cast<unsigned>(hr), context);
        OutputDebugStringA(buf);
        std::fprintf(stderr, "%s", buf);
    }
    return false;
}

} // namespace xeniphs
