#pragma once

#include "common/types.h"
#include "upscaler/upscale_session.h"
#include <functional>
#include <string>

namespace xeniphs {

class LiveTunerWindow {
public:
    using ConfigCallback = std::function<void(const UpscalerConfig&)>;

    LiveTunerWindow() = default;
    ~LiveTunerWindow();

    LiveTunerWindow(const LiveTunerWindow&) = delete;
    LiveTunerWindow& operator=(const LiveTunerWindow&) = delete;

    bool Create(HINSTANCE hInst, HWND ownerHwnd, const UpscalerConfig& initialCfg, ConfigCallback onChanged);
    void Destroy();

    void ToggleVisible();
    void SetVisible(bool visible);
    bool IsVisible() const;

    void SyncFromConfig(const UpscalerConfig& cfg);
    void UpdateTelemetry(const LiveTelemetry& telem, bool active);
    HWND Hwnd() const { return hwnd_; }

private:
    static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    void CreateControls();
    void ReadControlsToConfig();
    void ApplyConfigToControls();
    void UpdateValueLabels();
    void EnableSmaaControls(bool enabled);
    void SavePresetDialog();
    void LoadPresetDialog();
    void CopyPresetToClipboard();
    void SetStatus(const std::wstring& msg);
    int Scale(int px) const;

    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;
    HFONT boldFont_ = nullptr;
    UINT dpi_ = 96;
    bool syncing_ = false;

    UpscalerConfig config_{};
    ConfigCallback onChanged_;

    // Controls
    HWND telemLabel_ = nullptr;
    HWND presetCombo_ = nullptr;
    HWND aaCombo_ = nullptr;
    HWND splitCombo_ = nullptr;
    HWND bypassChk_ = nullptr;

    struct SliderRow {
        HWND slider = nullptr;
        HWND valueLabel = nullptr;
        int minInt = 0;
        int maxInt = 100;
        float scale = 0.01f;
        bool isInt = false;
    };

    SliderRow slSplitPos_{};
    SliderRow slSharp_{};
    SliderRow slMaxLobe_{};
    SliderRow slAntiHalo_{};
    SliderRow slNoiseSup_{};
    SliderRow slCnnGain_{};
    SliderRow slEasuMix_{};
    SliderRow slTextGuard_{};
    SliderRow slAntiRing_{};

    HWND smaaOverrideChk_ = nullptr;
    SliderRow slSmaaThresh_{};
    SliderRow slSmaaSteps_{};
    SliderRow slSmaaDiag_{};
    SliderRow slSmaaAaGuard_{};
    SliderRow slSmaaUiProt_{};

    HWND statusLabel_ = nullptr;
};

} // namespace xeniphs
